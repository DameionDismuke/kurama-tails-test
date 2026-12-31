pipeline {

    agent any

    parameters {
        string(
            name: 'PYTHON_BIN',
            defaultValue: '/opt/homebrew/bin/python3.12',
            description: 'Python executable on Jenkins agent'
        )
        booleanParam(
            name: 'PROMOTE_RELEASE',
            defaultValue: false,
            description: 'Promote a validated main build to the local release'
        )
    }

    options {
        skipDefaultCheckout(true)
        disableConcurrentBuilds()
        timeout(time: 40, unit: 'MINUTES')

        buildDiscarder(
            logRotator(numToKeepStr: '10')
        )
    }

    environment {
        KURAMA_PROVIDER = 'gemini'
        GOOGLE_GENAI_USE_VERTEXAI = 'FALSE'
        PYTHONUNBUFFERED = '1'
    }

    stages {

        
        stage('Checkout') {

            steps {

                deleteDir()

                script {

                    def checkoutInfo = checkout scm

                    env.CHECKED_OUT_BRANCH =
                        checkoutInfo.GIT_BRANCH ?: ''

                    env.GIT_SHA = sh(
                        script: 'git rev-parse HEAD',
                        returnStdout: true
                    ).trim()

                    env.KURAMA_IMAGE =
                        "kurama:sha-${env.GIT_SHA}-b${env.BUILD_NUMBER}"

                    echo "Branch: ${env.CHECKED_OUT_BRANCH}"

                    echo "Commit: ${env.GIT_SHA}"

                    echo "Candidate image: ${env.KURAMA_IMAGE}"
                }
            }
        }


        
        stage('Prepare Environment') {
            steps {
                script {
                    env.PYTHON_BIN = params.PYTHON_BIN?.trim() ?: 'python3.12'
                }

                sh '''
                    echo "Using Python: $PYTHON_BIN"

                    "$PYTHON_BIN" --version

                    "$PYTHON_BIN" -m venv .venv

                    .venv/bin/python --version
                '''
            }
        }


        stage('Install Dependencies') {
            steps {
                sh '''
                    .venv/bin/python -m pip install --upgrade pip
                    .venv/bin/python -m pip install -r requirements.txt
                '''
            }
        }

        stage('Dependency Validation') {
            steps {
                sh '''
                    .venv/bin/python -m pip check
                '''
            }
        }

        stage('Syntax Verification') {
            steps {
                sh '''
                    .venv/bin/python -m compileall -q kurama tests mcp_server.py mcp_client.py
                '''
            }
        }

        stage('Automated Tests') {
            steps {
                sh '''
                    mkdir -p ci-results

                    status=0

                    .venv/bin/python -m unittest discover -s tests -v > ci-results/unittest.log 2>&1 || status=$?

                    cat ci-results/unittest.log

                    exit "$status"
                '''
            }
        }


        stage('Docker Environment') {

            steps {

                script {

                    env.PATH =
                        "${env.HOME}/.docker/bin:" +
                        "/opt/homebrew/bin:" +
                        "/usr/local/bin:" +
                        "${env.PATH}"
                }

                sh '''
                    command -v docker

                    docker context show

                    docker version

                    docker compose version
                '''
            }
        }


        stage('Build Versioned Image') {

            steps {

                sh '''
                    docker build \
                        --label "org.opencontainers.image.revision=$GIT_SHA" \
                        --tag "$KURAMA_IMAGE" \
                        .

                    docker image inspect \
                        --format '{{.Id}}' \
                        "$KURAMA_IMAGE"
                '''
            }
        }


        stage('Container Regression Tests') {

            steps {

                sh '''
                    mkdir -p ci-results

                    status=0

                    docker run --rm \
                        -e KURAMA_PROVIDER=gemini \
                        -e GOOGLE_GENAI_USE_VERTEXAI=FALSE \
                        "$KURAMA_IMAGE" \
                        python -m unittest discover -s tests -v \
                        > ci-results/docker-unittest.log 2>&1 \
                        || status=$?

                    cat ci-results/docker-unittest.log

                    exit "$status"
                '''
            }
        }


        stage('Container Smoke Tests') {

            steps {

                sh '''
                    status=0

                    docker run --rm -i \
                        -e KURAMA_PROVIDER=gemini \
                        -e GOOGLE_GENAI_USE_VERTEXAI=FALSE \
                        "$KURAMA_IMAGE" \
                        python - < scripts/smoke_test.py \
                        > ci-results/smoke.log 2>&1 \
                        || status=$?

                    cat ci-results/smoke.log

                    exit "$status"
                '''
            }
        }


        stage('Release Candidate Manifest') {

            steps {

                sh '''
                    IMAGE_ID=$(docker image inspect \
                        --format '{{.Id}}' "$KURAMA_IMAGE")

                    {
                        echo "image=$KURAMA_IMAGE"
                        echo "image_id=$IMAGE_ID"
                        echo "commit=$GIT_SHA"
                        echo "build=$BUILD_NUMBER"
                        echo "branch=$CHECKED_OUT_BRANCH"
                        echo "validation=passed"
                        echo "created_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
                    } > ci-results/release-manifest.txt

                    cat ci-results/release-manifest.txt
                '''
            }
        }



        stage('Live Release Validation') {

            when {
                expression {
                    return params.PROMOTE_RELEASE
                }
            }

            steps {

                script {

                    if (!(env.CHECKED_OUT_BRANCH in [
                        'origin/main',
                        'refs/remotes/origin/main',
                        'main'
                    ])) {

                        error('Only main may be promoted')
                    }
                }

                sh '''
                    status=0

                    docker run --rm -i \
                        -e KURAMA_PROVIDER=ollama \
                        -e OLLAMA_API_BASE=http://host.docker.internal:11434 \
                        "$KURAMA_IMAGE" \
                        python - --live < scripts/smoke_test.py \
                        > ci-results/live-smoke.log 2>&1 \
                        || status=$?

                    cat ci-results/live-smoke.log

                    exit "$status"
                '''
            }
        }



        stage('Release Approval and Promotion') {

            when {
                expression {
                    return params.PROMOTE_RELEASE
                }
            }

            steps {

                timeout(time: 10, unit: 'MINUTES') {

                    input(
                        message: "Promote ${env.KURAMA_IMAGE}?",
                        ok: 'Approve Release'
                    )
                }

                sh '''
                    REMOTE_MAIN=$(git ls-remote origin \
                        refs/heads/main | cut -f1)

                    if [ "$REMOTE_MAIN" != "$GIT_SHA" ]; then

                        echo "Main changed since checkout"
                        echo "Run a fresh build before release"

                        exit 1

                    fi

                    bash scripts/release.sh \
                        promote "$KURAMA_IMAGE"

                    docker image inspect \
                        --format '{{.Id}}' kurama:release \
                        > ci-results/deployed-image.txt

                    echo "KURAMA DEPLOYMENT COMPLETE"
                '''
            }
        }





    }

    post {

        always {
            archiveArtifacts(
                artifacts: 'ci-results/*.log,ci-results/*.txt',
                allowEmptyArchive: true,
                fingerprint: true
            )
        }

        success {
            echo 'KURAMA CI PASSED'
        }

        failure {
            echo 'KURAMA CI FAILED'
        }

        aborted {
            echo 'KURAMA CI ABORTED'
        }
    }
}

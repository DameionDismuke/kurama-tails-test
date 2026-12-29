pipeline {

    agent any

    parameters {
        string(
            name: 'PYTHON_BIN',
            defaultValue: 'python3.12',
            description: 'Python executable on Jenkins agent'
        )
    }

    options {
        skipDefaultCheckout(true)
        disableConcurrentBuilds()
        timeout(time: 15, unit: 'MINUTES')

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
                checkout scm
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
    }

    post {

        always {
            archiveArtifacts(
                artifacts: 'ci-results/unittest.log',
                allowEmptyArchive: true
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

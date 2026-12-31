#!/usr/bin/env bash

set -euo pipefail

ACTION="${1:-}"

case "$ACTION" in

    promote)

        CANDIDATE="${2:?Candidate image required}"

        case "$CANDIDATE" in
            kurama:sha-*) ;;
            *)
                echo "Invalid candidate image"
                exit 1
                ;;
        esac

        CANDIDATE_ID=$(docker image inspect \
            --format '{{.Id}}' "$CANDIDATE")

        if docker image inspect kurama:release \
            >/dev/null 2>&1; then

            CURRENT_ID=$(docker image inspect \
                --format '{{.Id}}' kurama:release)

            if [ "$CURRENT_ID" = "$CANDIDATE_ID" ]; then

                echo "Candidate is already released"
                exit 0

            fi

            docker image tag \
                "$CURRENT_ID" kurama:previous

        fi

        docker image tag \
            "$CANDIDATE_ID" kurama:release

        echo "KURAMA RELEASE PROMOTED"
        echo "Candidate: $CANDIDATE"
        echo "Image ID: $CANDIDATE_ID"
        ;;

    rollback)

        PREVIOUS_ID=$(docker image inspect \
            --format '{{.Id}}' kurama:previous)

        docker image tag \
            "$PREVIOUS_ID" kurama:release

        echo "KURAMA ROLLBACK COMPLETED"
        echo "Restored image: $PREVIOUS_ID"
        ;;

    *)

        echo "Usage:"
        echo "  release.sh promote IMAGE"
        echo "  release.sh rollback"

        exit 1
        ;;

esac

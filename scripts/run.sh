#!/usr/bin/env bash
# Alias for the unified web host (all pages on one port).
exec "$(dirname "$0")/host.sh" "$@"

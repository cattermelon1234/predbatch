# Source from ~/.bashrc on every Lambda node that mounts the shared filesystem.
# Keeps the Hugging Face cache/login, uv's Python, and uv's cache on the shared
# disk so model weights and .venv survive moving to a new node.
NODE_ENV_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
SHARED_ROOT="${SHARED_ROOT:-$(dirname -- "$NODE_ENV_ROOT")}"
export HF_HOME="${HF_HOME:-$SHARED_ROOT/hf-home}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$SHARED_ROOT/uv-python}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$SHARED_ROOT/uv-cache}"
case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) export PATH="$HOME/.local/bin:$PATH" ;; esac

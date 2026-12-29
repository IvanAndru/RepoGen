"""``python -m repogen.native`` compiles the optional kernels."""

from repogen.native import build, load

if __name__ == "__main__":
    path = build()
    if load() is None:
        raise SystemExit(f"Built {path}, but it could not be loaded")
    print(f"Native kernels ready: {path}")

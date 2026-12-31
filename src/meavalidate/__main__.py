"""Allow running ``python -m meavalidate ...`` directly."""
from meavalidate.cli import main

if __name__ == "__main__":
    raise SystemExit(main())

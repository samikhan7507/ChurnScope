"""Container start-up: make sure a usable model exists before the API starts serving.

  * model loads fine            -> nothing to do
  * no model / unreadable model -> train from the dataset (e.g. first run, or library upgrade)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.model_store import ModelStore  # noqa: E402
from churnscope import get_logger, load_config, resolve, train  # noqa: E402

log = get_logger("bootstrap")


def main() -> None:
    cfg = load_config()
    if ModelStore(cfg).load():
        log.info("Model already available; skipping training")
        return
    data = resolve(cfg["data"]["raw_path"])
    if not data.exists():
        log.error("No model and no dataset at %s: the API will start but report 'not ready'.", data)
        return
    log.info("No usable model: training from %s", data)
    train.run(cfg, promote=True)


if __name__ == "__main__":
    main()

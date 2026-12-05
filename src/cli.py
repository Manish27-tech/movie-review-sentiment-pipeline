"""Command line interface for training, serving and scoring reviews."""

from __future__ import annotations

import argparse
import json

import uvicorn

from .config import DEFAULT_CV_FOLDS, DEFAULT_TEST_SIZE, DEFAULT_THRESHOLD, MODEL_PATH
from .predict import load_predictor
from .train import train_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Movie review sentiment pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Train and export the sentiment model")
    train.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    train.add_argument("--cv-folds", type=int, default=DEFAULT_CV_FOLDS)
    train.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)

    serve = subparsers.add_parser("serve", help="Run the FastAPI service")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")

    info = subparsers.add_parser("info", help="Print saved model metadata")
    info.add_argument("--model", default=str(MODEL_PATH))

    predict = subparsers.add_parser("predict", help="Score one review")
    predict.add_argument("--text", required=True)
    predict.add_argument("--threshold", type=float, default=None)
    predict.add_argument("--model", default=str(MODEL_PATH))
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        train_pipeline(test_size=args.test_size, cv_folds=args.cv_folds, threshold=args.threshold)
    elif args.command == "serve":
        uvicorn.run("src.api:app", host=args.host, port=args.port, reload=args.reload)
    elif args.command == "info":
        predictor = load_predictor(args.model)
        print(json.dumps(predictor.info(), indent=2, ensure_ascii=False))
    elif args.command == "predict":
        predictor = load_predictor(args.model)
        print(json.dumps(predictor.predict_one(args.text, threshold=args.threshold), indent=2))


if __name__ == "__main__":
    main()

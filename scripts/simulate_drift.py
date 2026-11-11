"""Send shifted observations to the running API to demonstrate drift."""

import argparse

import httpx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--count", type=int, default=30)
    args = parser.parse_args()
    payload = {
        "N": 130, "P": 10, "K": 180, "temperature": 45,
        "humidity": 20, "ph": 3, "rainfall": 1200,
    }
    with httpx.Client(base_url=args.url) as client:
        for _ in range(args.count):
            response = client.post("/predict", json=payload)
            response.raise_for_status()
    print(f"{args.count} requêtes de drift envoyées à {args.url}.")


if __name__ == "__main__":
    main()

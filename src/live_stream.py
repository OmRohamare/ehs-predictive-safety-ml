"""
Standalone Continuous Synthetic Data Streamer CLI
Run this in a separate terminal if you want synthetic incidents, observations,
and trainings to stream continuously into data/*.csv in the background.

Usage:
    python src/live_stream.py --interval 5 --incidents 2 --observations 5 --trainings 1
"""

import argparse
import time
from datetime import datetime
from data_generator import append_live_batch


def main():
    parser = argparse.ArgumentParser(description="Continuous Synthetic EHS Data Streamer")
    parser.add_argument("--interval", type=float, default=5.0, help="Seconds between generated batches")
    parser.add_argument("--incidents", type=int, default=2, help="New incidents per batch")
    parser.add_argument("--observations", type=int, default=5, help="New observations per batch")
    parser.add_argument("--trainings", type=int, default=1, help="New training sessions per batch")
    parser.add_argument("--max-batches", type=int, default=0, help="Stop after N batches (0 = run forever)")
    args = parser.parse_args()

    batch = 0
    print(f"[EHS Live Stream] Starting continuous generator every {args.interval}s (Ctrl+C to stop)...")
    try:
        while True:
            batch += 1
            res = append_live_batch(
                n_incidents=args.incidents,
                n_observations=args.observations,
                n_trainings=args.trainings,
            )
            ts = datetime.now().strftime("%H:%M:%S")
            print(
                f"[{ts}] Batch #{batch} | +{res['added_incidents']} inc "
                f"(Total: {res['total_incidents']:,}), +{res['added_observations']} obs "
                f"(Total: {res['total_observations']:,}), +{res['added_trainings']} trn "
                f"(Total: {res['total_trainings']:,})"
            )
            if args.max_batches > 0 and batch >= args.max_batches:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n[EHS Live Stream] Stopped cleanly.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# extract monthly NDVI, NDMI, MNDWI and LST statistics from road offsets.

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from roadkill_ml.macro_features import OffsetExtractionConfig, run_offset_extraction


def main():
    parser = argparse.ArgumentParser(description='extract monthly Landsat statistics from road offsets.')
    parser.add_argument('--input-csv', required=True, help='Observation CSV with Year, Month and Km.')
    parser.add_argument('--geometry-dir', default='data/road_offsets')
    parser.add_argument('--output-dir', default='data')
    parser.add_argument('--offsets', nargs='+', type=int, choices=(500, 1000), default=[500, 1000])
    parser.add_argument('--batch-size', type=int, default=50)
    parser.add_argument('--crs', default='EPSG:32722')
    parser.add_argument('--retries', type=int, default=3)
    parser.add_argument('--credentials-path')
    parser.add_argument('--ee-project')
    args = parser.parse_args()

    config = OffsetExtractionConfig(**vars(args))
    try:
        run_offset_extraction(config)
    except (RuntimeError, ValueError, OSError) as exc:
        parser.exit(1, f'Extraction stopped: {exc}\n')


if __name__ == '__main__':
    main()
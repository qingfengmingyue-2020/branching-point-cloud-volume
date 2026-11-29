"""Portable runner for the preserved paper algorithm; coordinates are in meters."""
from pathlib import Path
import argparse, csv, hashlib, importlib.util, json, math
import numpy as np

def save_json(path, value):
    def convert(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=convert), encoding='utf-8')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New output directory; existing paths are refused')
    parser.add_argument('--config', type=Path, default=Path(__file__).parent / 'configs/paper_default.json')
    parser.add_argument('--no-decomposition', action='store_true')
    args = parser.parse_args()
    if not args.input.is_file(): parser.error('Input file does not exist')
    if args.output.exists(): parser.error('Choose a new output directory')
    src = Path(__file__).parent / 'code/paper_algorithm.py'
    spec = importlib.util.spec_from_file_location('paper_algorithm', src)
    p = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p)
    settings = json.loads(args.config.read_text(encoding='utf-8-sig'))
    allowed = {'THICKNESS', 'D_SHORT', 'TOP_BAND_WIDTH', 'WORKING_VOXEL', 'DETAIL_VOXEL',
               'CORE_FACTOR', 'AREA_METHOD', 'ANGULAR_BINS', 'GUARD_OPEN_COMPONENTS',
               'ALLOW_COMPONENT_BAND_EXPANSION', 'ENABLE_SURFACE_CLOSURE_GATE'}
    for key, value in settings.items():
        if key not in allowed: parser.error('Unsupported configuration key: ' + key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and (not math.isfinite(value) or value <= 0):
            parser.error('Numeric settings must be finite and positive: ' + key)
        setattr(p, key, value)
    p.OPEN_VIEWER = False
    points = p.read_points(args.input)
    if len(points) < 12 or not np.isfinite(points).all(): parser.error('Need at least 12 finite input points')
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / 'run_settings.json', {'parameters': settings, 'decomposition': not args.no_decomposition,
              'algorithm_sha256': hashlib.sha256(src.read_bytes()).hexdigest(),
              'input_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(), 'point_count': len(points)})
    try:
        if args.no_decomposition:
            labels = np.zeros(len(points), dtype=np.int64)
        else:
            labels, events, segmentation = p.segment_in_memory(points)
            save_json(args.output / 'segmentation.json', segmentation)
            save_json(args.output / 'cut_events.json', events)
        labels = np.asarray(labels)
        if labels.shape != (len(points),) or np.any(labels < 0): raise ValueError('Invalid point ownership')
        np.savez_compressed(args.output / 'partition_labels.npz', labels=labels)
        rows = []
        for label in np.unique(labels):
            ids = np.flatnonzero(labels == label)
            result = p.calculate_part(points[ids])
            folder = args.output / ('part_%03d' % label)
            folder.mkdir()
            with (folder / 'sections.csv').open('w', encoding='utf-8-sig', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(result['layers'][0]))
                writer.writeheader(); writer.writerows(result['layers'])
            save_json(folder / 'frame.json', result['transform'])
            save_json(folder / 'diagnostics.json', {'warnings': result['warnings'], 'area_routes': result['area_route_counts']})
            rows.append({'label': int(label), 'point_count': len(ids), 'volume_m3': float(result['volume_m3'])})
        total = math.fsum(r['volume_m3'] for r in rows)
        if not math.isfinite(total): raise ValueError('Non-finite volume')
        save_json(args.output / 'summary.json', {'complete': True, 'parts': rows, 'part_count': len(rows), 'total_volume_m3': total})
        print('Total volume: %.9f m^3' % total)
    except BaseException as error:
        save_json(args.output / 'failure.json', {'complete': False, 'error': str(error)})
        raise

if __name__ == '__main__': main()

"""Evaluate previously locked RCR checkpoints without any training or selection."""
import argparse
import json
import shutil
import traceback
from pathlib import Path

import numpy as np
import torch

from src.experiment_preflight import sha256
from src.experiments import reference_models as ref
from src.experiments.artifacts import Efficiency, package_cell
from src.experiments.battery_data import Bundle, check, window_starts, write_json
from src.experiments.battery_smoke import run_smoke
from src.runners.run_battery_formal import (
    calibrate, evaluate, score_part, seed_all, source_manifest,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'bundle', 'weights', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    mode = plan['evaluation_mode']
    check(plan['approved'] and mode in ('locked_checkpoint_scale_evaluation', 'locked_checkpoint_raw_evaluation'), 'Unapproved evaluation')
    job = next(j for j in plan['cells'] if j['dataset'] == args.dataset)
    locked = next(s for s in plan['selection_lock']['selections'] if s['dataset'] == args.dataset)
    candidate = job.get('source_candidate', job['experiment'])
    check(candidate == locked['candidate'] and not job['retrain'], 'Candidate changed')
    cfg = job['config']
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda:0')
    check(torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(device), 'Formal T4 required')
    check(torch.__version__ == '2.11.0+cu130' and np.__version__ == '2.1.3', 'Numerical environment changed')
    out = args.output / args.dataset / job['experiment'] / 'seed3407'
    out.mkdir(parents=True, exist_ok=True)
    check(not (out / 'complete.json').exists(), 'Do not overwrite completed evaluation')
    meter = Efficiency(out, device)
    try:
        source = source_manifest(plan)
        for filename, expected in plan['expected_source_files'].items():
            check(sha256(ref.ROOT / filename) == expected, 'Source changed: ' + filename)
        # Disposable synthetic fixture only; the selected checkpoint is loaded afterwards.
        run_smoke(out / 'numerical_checks', device, args.dataset, [job['experiment']], args.plan)
        with meter.phase('input_load_verify'):
            bundle = Bundle(args.bundle, args.dataset, plan['data'][args.dataset], verify=True)
            check(sha256(bundle.root / 'bundle_manifest.json') == plan['bundle_manifests'][args.dataset], 'Bundle version changed')
            check(not any(bundle.mapping['train']['labels']) and not any(bundle.mapping['validation']['labels']), 'Calibration/validation must be normal')
        checkpoint = args.weights / (args.dataset + '_selected.pt')
        check(sha256(checkpoint) == locked['checkpoint_sha256'], 'Locked checkpoint mismatch')
        seed_all(cfg['seed'])
        architecture = dict(plan['models']['rcr'], **job.get('architecture_overrides', {}))
        model, compatibility = ref.build('rcr', device, architecture)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=True)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        meter.record['parameters_total'] = sum(p.numel() for p in model.parameters())
        meter.record['parameters_trainable'] = 0
        shutil.copyfile(checkpoint, out / 'selected.pt')
        write_json(out / 'effective_config.json', job)
        write_json(out / 'plan_snapshot.json', plan)
        write_json(out / 'selection.json', locked)
        identity = dict(plan_sha256=sha256(args.plan), source=source, job=job,
                        selection_lock_sha256=plan['selection_lock_sha256'],
                        bundle_manifest_sha256=plan['bundle_manifests'][args.dataset],
                        checkpoint_sha256=locked['checkpoint_sha256'],
                        evaluation_runner_sha256=sha256(Path(__file__)), training=False)
        write_json(out / 'protocol_manifest.json', identity)
        # Reproduce the full normal-validation selection objective before any test scoring.
        positions, _ = window_starts(bundle.lengths['validation'], cfg['span'], cfg['validation_stride'])
        total = 0.0
        with meter.phase('locked_validation_reproduction', windows=len(positions)), torch.no_grad():
            for lo in range(0, len(positions), cfg['validation_batch']):
                x = torch.as_tensor(bundle.batch('validation', positions[lo:lo+cfg['validation_batch']], cfg['span']), device=device)
                loss = ref.terms('rcr', model, x, locked['selected_epoch'])[0]
                check(torch.isfinite(loss).item(), 'Nonfinite validation loss')
                total += loss.item() * len(x)
        actual = total / len(positions)
        check(np.isclose(actual, locked['normal_validation_loss'], rtol=1e-5, atol=1e-13), 'Selected validation objective not reproduced')
        write_json(out / 'preflight.json', dict(status='passed', source_and_bundle_verified=True,
                   checkpoint_verified=True, compatibility=compatibility,
                   numerical_checks='numerical_checks/smoke.json', actual_validation_loss=actual,
                   expected_validation_loss=locked['normal_validation_loss'],
                   validation_windows=len(positions), train_windows=len(window_starts(bundle.lengths['train'], cfg['span'], cfg['train_stride'])[0])))
        print(json.dumps(dict(dataset=args.dataset, phase=mode, validation_loss=actual)), flush=True)
        cal = calibrate(model, cfg, bundle, out, device, meter) if mode == 'locked_checkpoint_scale_evaluation' else None
        val, _ = score_part('rcr', model, cfg, bundle, 'validation', out, device, meter, cal, None)
        test, labels = score_part('rcr', model, cfg, bundle, 'test', out, device, meter, cal, None)
        result = dict(evaluate(test, val, labels), dataset=args.dataset, experiment=job['experiment'],
                      seed=cfg['seed'], evaluation_level='entity' if args.dataset == 'Brand1' else 'snippet')
        write_json(out / 'metrics.json', result)
        check(sha256(out / 'selected.pt') == locked['checkpoint_sha256'], 'Weights changed during evaluation')
        meter.close()
        names = ['selected.pt', 'metrics.json', 'validation_scores.npz', 'test_scores.npz',
                 'validation_native.npy', 'test_native.npy', 'validation_native_mapping.npz', 'test_native_mapping.npz']
        if cal is not None:
            names.append('calibration.npz')
        else:
            check(not (out / 'calibration.npz').exists(), 'Raw evaluation contains stale calibration')
        write_json(out / 'complete.json', dict(status='complete', plan_sha256=sha256(args.plan),
                   artifacts_sha256={name: sha256(out / name) for name in names}))
        package_cell(out, args.output / 'archives', args.dataset + '_' + job['experiment'] + '_s3407')
        print(json.dumps(result), flush=True)
    except Exception:
        meter.close()
        write_json(out / 'status.json', dict(status='failed', error=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()

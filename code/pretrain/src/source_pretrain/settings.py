import json
from pathlib import Path
from causal_population.config import ExperimentConfig, ModelConfig, DataConfig, TrainConfig


def checkpoint_percentages(c):
    """Checkpoint boundaries in integer hundredths of a source epoch."""
    monitoring = c['monitoring']
    limit = 100 * c['training']['epochs']
    if 'checkpoint_milestones' not in monitoring:
        interval = monitoring.get('weights_every_epoch')
        if interval not in (.25, .5):
            raise ValueError('A legacy weight interval must be 0.25 or 0.5 epochs')
        stride = int(interval * 100)
        return range(stride, limit + 1, stride)
    if 'weights_every_epoch' in monitoring:
        raise ValueError('Choose one checkpoint schedule')
    milestones = monitoring['checkpoint_milestones']
    if not isinstance(milestones, list) or not milestones:
        raise ValueError('checkpoint_milestones must be a non-empty list')
    percentages = []
    for value in milestones:
        if type(value) not in (int, float) or not 0 < value <= c['training']['epochs']:
            raise ValueError('checkpoint_milestones must lie inside the training run')
        percent = round(100 * value)
        if percent / 100 != value or (percentages and percent <= percentages[-1]):
            raise ValueError('checkpoint_milestones must be strictly increasing in hundredths of an epoch')
        percentages.append(percent)
    return percentages


def load(path):
    c = json.loads(Path(path).read_text())
    required = {'schema', 'model', 'data', 'training', 'execution', 'sampling', 'monitoring'}
    if set(c) != required or c['schema'] != 'source_pass_pretrain_v1':
        raise ValueError('Unsupported configuration schema or unknown top-level keys')
    ModelConfig(**c['model']).validate()
    t, d, s, m = (c[k] for k in ('training', 'data', 'sampling', 'monitoring'))
    if not (t['epochs'] > 0 and 0 < t['min_lr'] <= t['peak_lr'] and t['warmup_transitions'] >= 0):
        raise ValueError('Invalid schedule')
    if any(t[k] < 1 for k in ('log_every', 'diagnostics_every', 'checkpoint_every', 'checkpoint_keep_last')):
        raise ValueError('Invalid logging/checkpoint interval')
    if not s['global_drop_last'] or s['packed_steps'] != d['transitions']:
        raise ValueError('This protocol requires whole suffixes and global drop_last')
    if d['population_size'] != c['model']['population_size'] or max(d['dimensions']) > c['model']['model_dim']:
        raise ValueError('Model/data shape mismatch')
    if m['automatic_bbob'] or m['probe_every_epoch'] != .25:
        raise ValueError('Use quarterly analytic probes and disable automatic BBOB')
    checkpoint_percentages(c)
    if c['execution']['amp_dtype'] not in ('bf16', 'float32'):
        raise ValueError('Unsupported precision')
    return c


def experiment(c, packs):
    t, d, e = c['training'], c['data'], c['execution']
    result = ExperimentConfig(
        ModelConfig(**c['model']),
        DataConfig(transitions=d['transitions'], expected_runs=d['expected_runs'],
                   dimensions=tuple(d['dimensions']), teacher=d['teacher'], archive_cache=d['archive_cache']),
        TrainConfig(epochs=t['epochs'], trajectories_per_rank=packs, microbatch_size=packs,
                    learning_rate=t['peak_lr'], min_lr_ratio=t['min_lr']/t['peak_lr'],
                    weight_decay=t['weight_decay'], grad_clip=t['grad_clip'], seed=t['seed'],
                    warmup_updates=0, **e), 'accepted_only')
    result.validate()
    return result

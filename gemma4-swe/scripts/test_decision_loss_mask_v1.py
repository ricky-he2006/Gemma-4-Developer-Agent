#!/usr/bin/env python3
"""Context-only supplied localization must never become an SFT target."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('trainer', ROOT / 'gemma4-swe/train/train_lora.py')
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)


def action(name, **extra):
    return dict(role='assistant', tool_calls=[{'function': {'name': name, 'arguments': {}}}], **extra)


def main():
    messages = [dict(role='user', content='issue'), action('run_command', loss=False),
                dict(role='tool', content='supplied localization'), action('read_file'),
                dict(role='tool', content='source read result'), action('submit_patch')]
    prefixes = []

    def render(_tokenizer, prefix, *_args):
        prefixes.append(prefix)
        assert prefix[-1]['loss'] is True
        assert all(m.get('loss') is False for m in prefix[:-1] if m['role'] == 'assistant')
        return [10, 20], [False, True]

    trainer.render_messages = render
    samples = trainer.build_decision_samples(None, [('example', messages)], False)
    assert [row[0] for row in samples] == ['example@action_3', 'example@action_5']
    assert prefixes[0][1]['tool_calls'][0]['function']['name'] == 'run_command'
    assert prefixes[0][2]['content'] == 'supplied localization'
    assert not any(m.get('content') == 'source read result' for m in prefixes[0])
    assert samples[0][2] == [-100, 20]
    assert messages[1]['loss'] is False
    print('PASS: supplied localization stays context-only; no future results or unmasked prior actions')


if __name__ == '__main__':
    main()

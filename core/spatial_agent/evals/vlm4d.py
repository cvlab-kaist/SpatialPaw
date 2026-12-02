# Derived from SpatialClaw. Copyright (c) 2026-Present, NVIDIA Corporation & affiliates.
# Modifications Copyright (c) 2026, the SpatialPaw authors.
# For non-commercial scientific research use only; license terms in core/LICENSE.
"""VLM4D (real_mc.json + synthetic_mc.json). Sample ids are real_<id> / synth_<id> because the official ids repeat
across the two files. Videos: local copy of the official HF videos (<root>/<videos_real|videos_synthetic>/...).
Frames are read like DSI-Bench (VideoFrameBenchmarkMixin). No benchmark-specific prompt: question + A-D options only.
GT letter = the option whose text equals the official answer text. Score = exact letter match."""
import json, os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from spatial_agent.config import get_config
from spatial_agent.evals.base import BaseBenchmark, LazyVideoSample, VideoFrameBenchmarkMixin
from spatial_agent.evals.dsibench import _extract_letter
from spatial_agent.evals.scoring import get_prediction, write_json, write_results_summary



@dataclass
class VLM4DSample(LazyVideoSample):
    choices: Dict[str, str] = field(default_factory=dict)
    answer_text: str = ''


class VLM4DBench(VideoFrameBenchmarkMixin, BaseBenchmark):
    data_specific_prompt = ""

    def __init__(self, data_path: str, question_type: Optional[List[str]] = None):
        self._config = get_config()
        super().__init__(data_path, question_type)

    def read_data(self) -> None:
        # QA files (real_mc.json, synthetic_mc.json) and videos (videos_real/, videos_synthetic/); by default both
        # under the benchmark's data directory.
        QA_DIR = os.environ.get('SPATIALPAW_VLM4D_QA_DIR') or os.path.join(self.data_path, 'data')
        VIDEO_ROOT = (os.environ.get('SPATIALPAW_VLM4D_ROOT') or self.data_path).rstrip('/')
        for kind, fn in (('real', 'real_mc.json'), ('synth', 'synthetic_mc.json')):
            for x in json.load(open(os.path.join(QA_DIR, fn))):
                rel = x['video'].split('/resolve/main/')[1]
                group = '/'.join(rel.split('/')[:2]) if kind == 'real' else 'videos_synthetic'
                if self.question_type_filter and group not in self.question_type_filter:
                    continue
                ch = dict(x['choices']); letter = next(k for k, v in ch.items() if v == x['answer'])
                self.data.append(VLM4DSample(sample_id=f"{kind}_{x['id']}", question=x['question'], question_type=group, images=[],
                                             answer=letter, video=os.path.join(VIDEO_ROOT, rel), choices=ch, answer_text=x['answer'], _bench_ref=self))

    def extract_answer(self, prediction: str) -> str:
        return _extract_letter(prediction)

    def evaluate_single(self, sample, prediction: str) -> float:
        e = self.extract_answer(prediction)
        return 1.0 if e and e == sample.answer else 0.0

    def evaluate(self, predictions: Dict[Any, str], output_dir: Optional[str] = None) -> Dict[str, Any]:
        details = []
        for s in self.data:
            p = get_prediction(predictions, s.sample_id)
            if p is None or p == '':
                continue
            e = self.extract_answer(p)
            details.append(dict(sample_id=s.sample_id, group=s.question_type, ground_truth=s.answer, prediction=p, extracted=e, score=int(bool(e) and e == s.answer)))
        n = len(details)
        res = dict(total_samples=n, overall_accuracy=(sum(d['score'] for d in details) / n if n else 0.0), detailed_results=details)
        if output_dir:
            write_results_summary(output_dir, res); write_json(os.path.join(output_dir, 'results_details.json'), details)
        return res

    def pretty_print_results(self, results: Dict[str, Any]) -> None:
        print(f"VLM4D: {results['overall_accuracy']*100:.1f}% of {results['total_samples']}")

#!/usr/bin/env python
"""06_distillation · Step 1: the teacher (prompted LLM) labels the training pool.

  python 06_distillation/label_with_teacher.py --dataset banking77 --n-pool 3000

Routes the first N_POOL questions of train.jsonl (shuffled at preparation) with the prompted LLM and saves the
answers as results/preds/<dataset>__llm_prompted__train__last.npz. The gold labels are stored only to measure
how often the teacher agrees with them; the student never sees them.
"""
from routing.runner import add_model_args, base_parser, load_config, load_split, prompted_router, route_and_save


def main():
    ap = base_parser(__doc__.splitlines()[0], splits=("train",))
    add_model_args(ap)
    ap.add_argument("--n-pool", type=int, default=3000, help="number of training questions to label")
    a = ap.parse_args()
    a.split = "train"
    cfg = load_config(a.config)

    teacher, model_name, price_key = prompted_router(cfg, "llm_prompted", a.model)
    train, pool = load_split(a, limit=a.n_pool)
    route_and_save(teacher, a, train, pool, model_name, price_key)


if __name__ == "__main__":
    main()

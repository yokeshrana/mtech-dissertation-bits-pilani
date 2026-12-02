#!/usr/bin/env python
"""06_distillation · Step 4: inference with the distilled student (Step 3, training, is `python -m routing.qlora`).

  python 06_distillation/run_student.py --dataset banking77 --split test \
      --adapter adapters/banking77_distill_3000 --tag distill_3000

Writes results/preds/<dataset>__slm_qlora__<split>__last__<tag>.npz (+ .json).
"""
from routing.runner import add_model_args, base_parser, load_config, load_split, prompted_router, route_and_save


def main():
    ap = base_parser(__doc__.splitlines()[0])
    add_model_args(ap)
    ap.add_argument("--adapter", required=True, help="trained adapter folder, e.g. adapters/banking77_distill_3000")
    a = ap.parse_args()
    if not a.tag:
        ap.error("--tag is required (e.g. distill_3000) so runs with different adapters do not overwrite each other")
    cfg = load_config(a.config)

    router, model_name, price_key = prompted_router(cfg, "slm_qlora", a.model, adapter=a.adapter)
    train, data = load_split(a)              # zero-shot: train.jsonl is not used for examples
    route_and_save(router, a, train, data, model_name, price_key, adapter=a.adapter)


if __name__ == "__main__":
    main()

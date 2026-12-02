#!/usr/bin/env python
"""07_summary_routing · Step 2: route the synthetic conversations with the prompted LLM, using one of three inputs.

  python 07_summary_routing/route_conversations.py --dataset banking77 --mode last
  python 07_summary_routing/route_conversations.py --dataset banking77 --mode full
  python 07_summary_routing/route_conversations.py --dataset banking77 --mode summary   # needs step 1

last = latest message only · full = whole conversation · summary = step-1 summary + latest message.
Writes results/preds/<dataset>__llm_prompted__test__conv-<mode>.npz (+ .json).
"""
from routing.runner import add_model_args, base_parser, load_config, load_split, prompted_router, route_and_save


def main():
    ap = base_parser(__doc__.splitlines()[0], splits=("val", "test"))
    add_model_args(ap)
    ap.add_argument("--mode", required=True, choices=["last", "full", "summary"], help="what the router sees")
    ap.add_argument("--conv-file", help="override the conversation file name")
    a = ap.parse_args()
    cfg = load_config(a.config)

    router, model_name, price_key = prompted_router(cfg, "llm_prompted", a.model)
    train, conversations = load_split(a, conv=True, mode=a.mode, conv_file=a.conv_file)
    route_and_save(router, a, train, conversations, model_name, price_key, mode=a.mode, conv=True)


if __name__ == "__main__":
    main()

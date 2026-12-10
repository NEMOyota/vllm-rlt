"""Read distributed model snapshots through the Phase B worker, outside the timing path."""


def fixed(client, label, count, lengths, budgets):
    client["rpc"]("on-pad" + label)

    def one(j):
        n = budgets[j]
        body = dict(
            model="inkling",
            prompt=client["prompt"](j, lengths[j]),
            max_tokens=n,
            ignore_eos=True,
            temperature=0,
            allowed_token_ids=[42],
            seed=2411 + j,
            return_token_ids=True,
            request_id=f"qualC{count}s{j}",
        )
        ids = client["post"]("/v1/completions", json=body, timeout=150)["choices"][0]["token_ids"]
        if ids != [42] * n:
            raise ValueError("fixed-history response mismatch")
        return ids

    try:
        return client["group"](one, len(lengths))
    finally:
        client["rpc"]("off")

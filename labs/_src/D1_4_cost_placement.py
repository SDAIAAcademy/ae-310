# /// script
# requires-python = ">=3.11"
# dependencies = ["openai>=1.80", "python-dotenv>=1.1"]
# ///
# %% [markdown]
# # Lab 1.4 · Cost of two options
#
# Day 1 · Session 4 (Cost and placement of the options) · 25 min.
#
# The director of member services, who will sign the decision, asks what tuning costs and what it saves.
# You measure what a tuned model no longer sends with each request, price that saving where tokens are
# paid, spread the one-off cost of tuning over the requests one version of the adapter serves, and set
# both beside the two options of the case and where each processes a member's request. How a hosted and an
# owned machine are priced (utilisation, reserved pricing, break-even) is AE-312's subject: here the
# owned machine's monthly cost is supplied.
#
# **Reference state.** `data/prices.json`: published prices of three hosted models, with the day they
# were read. `data/onprem.json`: the chamber's planning figures (fictional assumptions of the case
# study). `data/requests_100.jsonl`. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · Measure tokens per request (5')
# - [ ] 2 · What the shorter request saves where tokens are paid (6')
# - [ ] 3 · Spread the one-off cost of tuning over the requests it serves (7')
# - [ ] 4 · Placement against cost (7')
# - [ ] ✱ Stretch · How often can the chamber afford to retrain?

# %%
#@setup
Q.banner("Lab 1.4")

# %%
import statistics

import prompts

requests = Q.load("requests_100")
prices = Q.read_json(Q.DATA / "prices.json")
onprem = Q.read_json(Q.DATA / "onprem.json")
SAR_PER_USD = 3.75
print(prices["note"])
print("read on", prices["read_on"], "from", prices["source"])
for m in prices["models"]:
    print(f"  {m['id']:26s} input {m['input_per_million']:.3f}  output {m['output_per_million']:.3f}  USD per million tokens  ({m['role']})")
print()
print(onprem["note"])

# %% [markdown]
# ## 1 · Measure tokens per request (5')
#
# A hosted model is paid by the token, and a prompted model reads its whole instructions on **every**
# request: the schema hints, the code table, the rules and the four examples of the frozen baseline. A
# tuned model needs none of that text; what it learnt is in the adapter.
#
# `Q.tokens(text)` is a rough count (about four characters of English or two and a half of Arabic for
# one token). A provider's own count on a real call replaces it.
#
# ✏️ **Exercise** · Complete `tokens_per_request`: the mean input tokens of a prompted request (the
# instructions, the examples and the request), the mean input tokens of a tuned model's request (the
# request alone), and the mean output tokens (the correct call).

# %%
val = {r["id"]: r for r in Q.load("requests_val")}
examples_text = "".join(val[i]["text"] + C.render_call(val[i]["gold"]) for i in prompts.EXAMPLE_IDS)


def tokens_per_request(rows):
    """Return (prompted_input, tuned_input, output): mean tokens per request."""
    fixed = Q.tokens(prompts.FROZEN) + Q.tokens(examples_text)
    # BEGIN SOLUTION
    request = statistics.mean(Q.tokens(r["text"]) for r in rows)
    output = statistics.mean(Q.tokens(C.render_call(r["gold"])) for r in rows)
    return fixed + request, request, output
    # END SOLUTION

# %%
# Check, with a safety net
try:
    prompted_in, tuned_in, out_tokens = tokens_per_request(requests)
    assert prompted_in > 10 * tuned_in > 0 and 15 < out_tokens < 80, (prompted_in, tuned_in, out_tokens)
except NotImplementedError:
    tuned_in = statistics.mean(Q.tokens(r["text"]) for r in requests)
    out_tokens = statistics.mean(Q.tokens(C.render_call(r["gold"])) for r in requests)
    prompted_in = Q.tokens(prompts.FROZEN) + Q.tokens(examples_text) + tuned_in
    print("tokens_per_request is not written yet: using the reference result")
print(f"prompted request: {prompted_in:6.0f} input tokens   tuned request: {tuned_in:4.0f} input tokens   answer: {out_tokens:3.0f} output tokens")
print(f"The prompted input is {prompted_in / tuned_in:.0f} times the request alone.")

# %% [markdown]
# ## 2 · What the shorter request saves where tokens are paid (6')
#
# A hosted model is paid by the token. The same small model, prompted or tuned, costs different amounts
# per request on a per-token price, because the tuned request carries no instructions.
#
# ✏️ **Exercise** · Complete `hosted_per_thousand`: the cost in riyals of 1,000 requests at a model's
# published prices (United States dollars per million tokens; SAR 3.75 to the dollar).

# %%
def hosted_per_thousand(model, input_tokens, output_tokens):
    # BEGIN SOLUTION
    usd = 1000 * (input_tokens * model["input_per_million"] + output_tokens * model["output_per_million"]) / 1_000_000
    return usd * SAR_PER_USD
    # END SOLUTION

# %%
models = {m["id"]: m for m in prices["models"]}
LARGE, SMALL = prices["models"][0]["id"], prices["models"][-1]["id"]
try:
    assert abs(hosted_per_thousand({"input_per_million": 1.0, "output_per_million": 2.0}, 1000, 500) - 7.5) < 1e-9
    price = hosted_per_thousand
except NotImplementedError:
    def price(m, i, o):
        return 1000 * (i * m["input_per_million"] + o * m["output_per_million"]) / 1e6 * SAR_PER_USD
    print("hosted_per_thousand is not written yet: using the reference result")
hosted = {name: price(m, prompted_in, out_tokens) for name, m in models.items()}
small_prompted, small_tuned = price(models[SMALL], prompted_in, out_tokens), price(models[SMALL], tuned_in, out_tokens)
saving = small_prompted - small_tuned
for name, sar in hosted.items():
    print(f"  prompted, {name:26s} SAR {sar:6.3f} per 1,000 requests")
print(f"  tuned,    {SMALL:26s} SAR {small_tuned:6.3f} per 1,000 requests")
print(f"the tuned request saves SAR {saving:.3f} per 1,000 on the small model's per-token price")

# %% [markdown]
# ## 3 · Spread the one-off cost of tuning over the requests it serves (7')
#
# Tuning is paid once for each version of the adapter: the engineer's hours building the data, and the GPU
# hours. A version serves requests until the next one replaces it, so its cost per request is the one-off
# cost divided by the requests it serves. Two questions follow: what does tuning add to each thousand
# requests, and how many requests would the shorter request need to pay the tuning back?
#
# ✏️ **Exercise** · Complete `tuning_per_thousand` and `payback_requests`.

# %%
t = onprem["tuning_one_off"]
one_off = t["engineer_hours"] * onprem["engineer_sar_per_hour"] + t["gpu_hours"] * t["gpu_sar_per_hour"]
volume = onprem["expected_requests_per_month"]
print(f"tuning, once per version: SAR {one_off:,.0f} ({t['engineer_hours']} engineer hours, {t['gpu_hours']} GPU hours)")


def tuning_per_thousand(one_off_sar, requests_per_month, months_per_version):
    """SAR per 1,000 requests: the one-off cost spread over the requests one version serves."""
    # BEGIN SOLUTION
    return one_off_sar / (requests_per_month * months_per_version / 1000)
    # END SOLUTION


def payback_requests(one_off_sar, saving_per_thousand):
    """Requests after which a saving per request has paid the one-off cost back."""
    # BEGIN SOLUTION
    return one_off_sar / (saving_per_thousand / 1000)
    # END SOLUTION

# %%
try:
    assert abs(tuning_per_thousand(12_000, 30_000, 4) - 100) < 1e-9 and abs(payback_requests(1_000, 2) - 500_000) < 1e-6
    amortised, payback = tuning_per_thousand(one_off, volume, 6), payback_requests(one_off, saving)
except NotImplementedError:
    amortised, payback = one_off / (volume * 6 / 1000), one_off / (saving / 1000)
    print("tuning_per_thousand or payback_requests is not written yet: using the reference result")
print(f"one version serving 6 months at {volume:,} a month: tuning adds SAR {amortised:,.2f} per 1,000 requests")
print(f"the token saving pays the tuning back after {payback:,.0f} requests: {payback / volume:,.0f} months at the chamber's volume")

# %% [markdown]
# ## 4 · Placement against cost (7')
#
# The case has two options: the large hosted model, and the tuned small model on the chamber's own
# accelerator. The accelerator's monthly cost is supplied below from the planning figures; AE-312 teaches
# how such a figure is built and when owning pays. Here it is an input.

# %%
monthly = ((onprem["accelerator_purchase_sar"] + onprem["server_and_installation_sar"]) / (onprem["useful_life_years"] * 12)
           + onprem["power_kw"] * 730 * onprem["electricity_sar_per_kwh"] + onprem["operations_hours_per_month"] * onprem["engineer_sar_per_hour"])
own_per_thousand = monthly / (volume / 1000)
even = monthly / (hosted[LARGE] / 1000)
Q.show("Two options at the chamber's volume", [
    ("option", "SAR per 1,000 requests", "where a request is processed", "meets the placement requirement"),
    (f"large hosted model ({LARGE})", f"{hosted[LARGE]:.2f}", "the provider's servers, outside the chamber", "no"),
    ("tuned small model, own accelerator", f"{own_per_thousand:.2f} + {amortised:.2f} tuning", "the chamber's own servers", "yes"),
])
print(f"\nthe accelerator: SAR {monthly:,.0f} a month whatever the volume; it would match the hosted price at about {even:,.0f} requests a month")
out = Q.artifacts("1.4") / "cost_table.json"
Q.write_json(out, {"prices_read_on": prices["read_on"], "hosted_sar_per_thousand": hosted, "onprem_monthly_sar": monthly,
                   "onprem_sar_per_thousand": own_per_thousand, "break_even_requests_per_month": even, "volume": volume,
                   "small_tuned_sar_per_thousand": small_tuned, "token_saving_sar_per_thousand": saving,
                   "tuning_one_off_sar": one_off, "tuning_sar_per_thousand_6_months": amortised, "tuning_payback_requests": payback})
print("saved", out.relative_to(Q.LABS))

# %% [markdown]
# 👀 **Look at** the three numbers together, and do not soften them. The token saving is real but small:
# on a per-token price it would take tens of millions of requests to pay the tuning back, and on the
# chamber's own machine a token costs nothing extra at all. Tuning is paid back in quality, not in tokens,
# and its one-off cost adds to every request a version serves. The hosted model is still far cheaper per
# request. What decides is the last column: the requests carry members' personal data, the chamber
# classifies them as Restricted, and its requirement is that they stay on its own servers. The memo must
# say exactly that: the chamber pays a premium for placement, this is the premium, and this is why it is
# worth paying.

# %% [markdown]
# ## ✱ Stretch · How often can the chamber afford to retrain?

# %%
for months in (1, 3, 6, 12):
    share = one_off / (volume * months / 1000)
    print(f"a new version every {months:2d} months: tuning adds SAR {share:7.2f} per 1,000 requests ({share / own_per_thousand:.0%} of serving)")
print("A schedule of retraining is a cost decision as well as a quality one: each version pays the engineer's hours again.")

# %% [markdown]
# ## Check yourself
#
# 1. Why does a tuned model read fewer input tokens than a prompted one?
# 2. An adapter version costs SAR 12,000 and serves 30,000 requests a month for four months. What does it add per thousand requests?
# 3. Which line of the cost table would change if the requests were public data?
#
# <details><summary>Answers</summary>
#
# 1. The prompted model reads the schema, the code table, the rules and the examples on every request.
#    The tuned model learnt the format and the behaviour; only the request is sent. (A code table that
#    changes still belongs in the context.)
# 2. SAR 100: 12,000 divided by 120 thousands of requests. A cost paid once is still a cost per request
#    once it is spread over the requests it serves.
# 3. The last column. With public data the placement requirement falls away and cost decides, and the
#    hosted model wins by a wide margin at this volume.
#
# </details>
#
# **Carry forward.** `artifacts/1.4/cost_table.json`: the cost section of the decision memo. Lab 4.3
# replaces the planning figure for requests per second with a measured one.

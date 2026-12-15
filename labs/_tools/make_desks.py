"""Write the desk-routing data of Lab 1.3 into labs/data/desks/ (run once by the course authors; committed).

    cd labs
    uv run python _tools/make_desks.py

The second task of the case: before the assistant writes a tool call, every request is routed to one of five
desks of the registry (membership, renewals, records, certificates, other). Members write in English,
in Modern Standard Arabic (MSA) and in Gulf dialect. Writes:

    data/desks/train.jsonl     400 labelled requests: mostly English and MSA, few in Gulf dialect,
                               all in the phrasings the registry desk has labelled before
    data/desks/val.jsonl       100 labelled requests, the same mix
    data/desks/test.jsonl      300 requests, 100 per variety; half in phrasings no labelled request uses
    data/desks/standin.json    what the scripted stand-in needs to answer the prompted-model questions

Standard library only, seed 313, the same bytes on every run. Companies come from the registry of
prepare_data.py: test requests use the test companies, labelled requests and the archive the training
companies, so no test company appears in anything a model learns from.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

LABS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LABS))

import chamber as C  # noqa: E402
import prepare_data as P  # noqa: E402

SEED = 313
OUT = LABS / "data" / "desks"
DESKS = ["membership", "renewals", "records", "certificates", "other"]
KIND_DESK = {"new": "membership", "renew": "renewals", "update_city": "records", "update_activity": "records",
             "certificate": "certificates", "out_of_scope": "other"}
KIND_WEIGHTS = [("new", 24), ("renew", 24), ("update_city", 10), ("update_activity", 10), ("certificate", 20), ("out_of_scope", 12)]
VARIETIES = ["en", "msa", "gulf"]
YEARS_GULF = {1: ["سنة"], 2: ["سنتين"], 3: ["ثلاث سنين"]}

OOS_EN, OOS_AR = P.T[("out_of_scope", "en")], P.T[("out_of_scope", "ar")]

# "seen": the phrasings of the labelled sets; "new": phrasings that only the test set and the archive use.
TEMPLATES = {
    ("new", "en"): {"seen": P.T[("new", "en")], "new": [
        "Hi, we are a new company in {city} ({act}) and want to join the chamber. {name}, CR {cr}.",
        "Membership application for {name}. Registration {cr}. Location: {city}. Line of business: {act}."]},
    ("new", "msa"): {"seen": P.T[("new", "ar")], "new": [
        "نود الانضمام إلى الغرفة: {name}، ومقرها {city}، ونشاطها {act}. رقم السجل التجاري {cr}.",
        "طلب انتساب باسم {name}. السجل {cr}. الموقع: {city}. مجال العمل: {act}."]},
    ("new", "gulf"): {"seen": [
        "السلام عليكم، ابي اسجل {name} عضو جديد في الغرفة. السجل {cr}، احنا في {city} وشغلنا {act}.",
        "حياكم الله، نبي نفتح عضوية باسم {name}. سجلنا التجاري {cr}، ومقرنا في {city}، ونشتغل في {act}."], "new": [
        "مرحبا، شركتنا {name} جديدة في {city} ونبي نصير أعضاء عندكم. شغلنا {act}، والسجل {cr}.",
        "ودنا ننضم للغرفة. احنا {name} من {city}، نشاطنا {act}، رقم السجل {cr}."]},
    ("renew", "en"): {"seen": P.T[("renew", "en")], "new": [
        "Our membership runs out next month. Please keep us on for another {years}. CR {cr}.",
        "{name} (CR {cr}) would like to continue its membership for {years}."]},
    ("renew", "msa"): {"seen": P.T[("renew", "ar")], "new": [
        "تنتهي عضويتنا الشهر القادم. نرجو استمرارها لمدة {years}. السجل التجاري {cr}.",
        "ترغب {name} (سجل {cr}) في استمرار عضويتها لمدة {years}."]},
    ("renew", "gulf"): {"seen": [
        "ابي اجدد عضويتنا {years}، السجل {cr}.",
        "عضويتنا بتخلص قريب، جددوها لنا {years} الله يعافيكم. رقم السجل {cr}."], "new": [
        "تكفون مددوا اشتراكنا {years}، السجل التجاري {cr}.",
        "{name} معكم، نبي نكمل معكم {years} زيادة. السجل {cr}."]},
    ("update_city", "en"): {"seen": P.T[("update_city", "en")], "new": [
        "Our address has changed: we are now in {city}. Registration {cr}.",
        "{name} has moved its main office to {city}; please correct our details. CR {cr}."]},
    ("update_city", "msa"): {"seen": P.T[("update_city", "ar")], "new": [
        "تغير عنواننا وأصبحنا في {city}. رقم السجل {cr}.",
        "نقلت {name} مكتبها الرئيس إلى {city}؛ نرجو تصحيح بياناتنا. السجل {cr}."]},
    ("update_city", "gulf"): {"seen": [
        "نقلنا المكتب الرئيسي إلى {city}، عدلوا بياناتنا الله يعافيكم. السجل {cr}.",
        "غيرنا مقرنا وصرنا في {city}. حدثوا السجل {cr} لو سمحتوا."], "new": [
        "ترى انتقلنا {city}، العنوان القديم ما عاد صحيح. السجل {cr}.",
        "مكتبنا الحين في {city} مو في المكان القديم، عدلوها عندكم. رقم السجل {cr}."]},
    ("update_activity", "en"): {"seen": P.T[("update_activity", "en")], "new": [
        "We no longer work in our old field; our business is now {act}. CR {cr}.",
        "Correction to our record: the activity should read {act}. Registration {cr}."]},
    ("update_activity", "msa"): {"seen": P.T[("update_activity", "ar")], "new": [
        "لم نعد نعمل في مجالنا السابق؛ أصبح نشاطنا {act}. السجل {cr}.",
        "تصحيح لبياناتنا: النشاط الصحيح هو {act}. رقم السجل {cr}."]},
    ("update_activity", "gulf"): {"seen": [
        "صار شغلنا في {act}، حدثوا النشاط للسجل {cr}.",
        "غيرنا نشاطنا إلى {act}، عدلوا بياناتنا. السجل {cr}."], "new": [
        "ما عدنا نشتغل في النشاط القديم، الحين شغلنا {act}. السجل {cr}.",
        "{name}: نشاطنا تغير وصار {act}، ودنا تعدلونه. رقم السجل {cr}."]},
    ("certificate", "en"): {"seen": P.T[("certificate", "en")], "new": [
        "We renewed last month and now need a {kind} for CR {cr}.",
        "Could you prepare a {kind}? It is for a tender. CR {cr}."]},
    ("certificate", "msa"): {"seen": P.T[("certificate", "ar")], "new": [
        "جددنا عضويتنا الشهر الماضي ونحتاج الآن {kind} للسجل {cr}.",
        "نرجو إعداد {kind} لتقديمها في مناقصة. السجل التجاري {cr}."]},
    ("certificate", "gulf"): {"seen": [
        "نبي {kind} للسجل {cr} بأسرع وقت.",
        "ممكن تطلعون لنا {kind}؟ السجل التجاري {cr}."], "new": [
        "محتاجين {kind} ضروري عشان معاملة، رقم السجل {cr}.",
        "جددنا عضويتنا الشهر اللي فات، والحين نبي {kind} للسجل {cr}."]},
    ("out_of_scope", "en"): {"seen": OOS_EN[:4], "new": OOS_EN[4:] + [
        "Do you know a good lawyer for a contract dispute in {city}?",
        "Who can translate our company documents into English?"]},
    ("out_of_scope", "msa"): {"seen": OOS_AR[:4], "new": OOS_AR[4:] + [
        "هل تعرفون محاميا لنزاع على عقد في {city}؟",
        "من يترجم وثائق شركتنا إلى الإنجليزية؟"]},
    ("out_of_scope", "gulf"): {"seen": [
        "عندنا مشكلة مع مورد في {city} ما سلم البضاعة، وش نسوي؟",
        "القاعة فاضية الشهر الجاي؟ نبي نسوي حفل تدشين منتج."], "new": [
        "ابي اطلع تأشيرة عمل لموظف جديد، تقدرون تساعدونا؟",
        "فاتورة الكهرباء حق محلنا في {city} غلط، مين نكلم؟",
        "عطونا قائمة بكل الشركات اللي تشتغل في {act}."]},
}


def request(rng: random.Random, company: dict, variety: str, phrasing: str, kind: str | None = None) -> dict:
    kind = kind or rng.choices([k for k, _ in KIND_WEIGHTS], [w for _, w in KIND_WEIGHTS])[0]
    lang = "en" if variety == "en" else "ar"
    city_en = rng.choice(C.CITY_EN)
    act = rng.choice(C.ACTIVITIES)
    years = rng.choice([1, 1, 2, 2, 3])
    cert = rng.choice(C.CERTIFICATE_KINDS)
    years_w = rng.choice(YEARS_GULF[years] if variety == "gulf" else (P.YEARS_EN if lang == "en" else P.YEARS_AR)[years])
    fill = dict(name=company["name_en"] if lang == "en" else company["name_ar"], cr=company["cr_number"],
                city=city_en if lang == "en" else C.CITY_AR[city_en], act=rng.choice(act[3] if lang == "en" else act[4]),
                years=years_w, kind=rng.choice((P.KIND_EN if lang == "en" else P.KIND_AR)[cert]))
    text = rng.choice(TEMPLATES[(kind, variety)][phrasing]).format(**fill)
    if kind != "out_of_scope" and rng.random() < 0.3:
        person = company["owner_en"] if lang == "en" else company["owner_ar"]
        text += " " + rng.choice(P.CONTACT[lang]).format(person=person, phone=company["owner_phone"], nid=company["owner_id"], email=company["owner_email"])
    return {"lang": lang, "variety": variety, "phrasing": phrasing, "kind": kind, "desk": KIND_DESK[kind], "text": text}


def make(rng, companies, counts: dict, phrasing_share_new: float, prefix: str) -> list[dict]:
    rows = []
    for variety, n in counts.items():
        for i in range(n):
            phrasing = "new" if i < round(n * phrasing_share_new) else "seen"
            rows.append(request(rng, rng.choice(companies), variety, phrasing))
    rng.shuffle(rows)
    seen_text, out = set(), []
    for r in rows:  # one text once: a repeated request would count twice
        if r["text"] in seen_text:
            continue
        seen_text.add(r["text"])
        out.append(r)
    return [{"id": f"{prefix}-{i + 1:04d}", **r} for i, r in enumerate(out)]


def build() -> dict:
    """The labelled sets and the unlabelled archive: 12,000 requests of earlier years, text only, every
    variety and phrasing, never a text of the labelled sets. `_tools/pretrain_encoder.py` reads the archive;
    it is not shipped."""
    base = P.build()  # the registry and its split of companies, unchanged
    test_c, train_c = base["companies"]["test"], base["companies"]["train"]
    rng = random.Random(SEED)
    train = make(rng, train_c, {"en": 180, "msa": 180, "gulf": 40}, 0.0, "K")
    val = make(rng, train_c, {"en": 45, "msa": 45, "gulf": 10}, 0.0, "KV")
    test = make(rng, test_c, {"en": 100, "msa": 100, "gulf": 100}, 0.5, "KT")
    labelled = {r["text"] for r in train + val + test}
    archive, seen = [], set()
    shares = [("en", 0.4), ("msa", 0.4), ("gulf", 0.2)]
    while len(archive) < 12000:
        variety = rng.choices([v for v, _ in shares], [w for _, w in shares])[0]
        r = request(rng, rng.choice(train_c), variety, rng.choice(["seen", "new"]))
        if r["text"] in labelled or r["text"] in seen:
            continue
        seen.add(r["text"])
        archive.append(r["text"])
    return dict(train=train, val=val, test=test, archive=archive)


def main() -> None:
    b = build()
    train, val, test, archive = b["train"], b["val"], b["test"], b["archive"]
    OUT.mkdir(parents=True, exist_ok=True)
    keep = ("id", "lang", "variety", "text", "desk")
    P.write_jsonl(OUT / "train.jsonl", [{k: r[k] for k in keep} for r in train])
    P.write_jsonl(OUT / "val.jsonl", [{k: r[k] for k in keep} for r in val])
    P.write_jsonl(OUT / "test.jsonl", [{k: r[k] for k in keep + ("phrasing",)} for r in test])
    index = {hashlib.sha256(r["text"].encode("utf-8")).hexdigest()[:16]: {"id": r["id"], "variety": r["variety"], "phrasing": r["phrasing"], "kind": r["kind"], "desk": r["desk"]}
             for r in train + val + test}
    P.write_json(OUT / "standin.json", index)
    for name, rows in (("train", train), ("val", val), ("test", test)):
        by = {v: sum(r["variety"] == v for r in rows) for v in VARIETIES}
        desks = {d: sum(r["desk"] == d for r in rows) for d in DESKS}
        print(f"{name:5s} {len(rows):4d} rows | {by} | {desks}")
    print(f"archive {len(archive)} lines (not written) | wrote {OUT}")


if __name__ == "__main__":
    main()

"""원재료 프로필: 문장, 표집, item·aux·user의 원재료 글 (설계서 4~5장) (make_profiles.py를 나눈 것, 10-4 D)."""

import csv
import random
from pathlib import Path

from profiles.prompts import DEFAULT_AUX_ITEMS_WORD
from profiles.prep import Prep, PrepError

# ---------------------------------------------------------------- sentences and sampling

def quote(name: str) -> str:
    """Design 4.1: names in single quotes. Quotes inside the name are kept as they are."""
    return f"'{name}'"


def join_names(quoted: list) -> str:
    """'A' / 'A', and 'B' / 'A', 'B', and 'C' (design 4.1: the author's format, comma even for two)."""
    if len(quoted) == 1:
        return quoted[0]
    return ", ".join(quoted[:-1]) + ", and " + quoted[-1]


def fill(template: str, **values: str) -> str:
    """Fill {head} / {tails} / {tail} and end with one '.'. A '.' already at the end of the template
    (validate_dataset only warns about it) is dropped first so it never doubles.
    str.replace, not str.format: other braces in a template must not break it."""
    text = template.rstrip()
    if text.endswith("."):
        text = text[:-1].rstrip()
    for key, value in values.items():
        text = text.replace("{" + key + "}", value)
    return text + "."


def name_order(prep: Prep, node: int) -> tuple:
    """Sort key: name by Unicode code point (design 4.1), node_idx breaks ties between equal names."""
    return prep.node_name(node), node


def forward_sentences(prep: Prep, head: int, edges: list) -> list:
    """Sentences for triples with this head: one per relation, its tails joined (design 4.1).
    edges: [(rel_idx, tail node_idx)]. Relations in rel_idx order, tails in name order."""
    by_rel = {}
    for rel, tail in edges:
        by_rel.setdefault(rel, []).append(tail)
    head_name = quote(prep.node_name(head))
    return [fill(prep.relations[rel].sentence, head=head_name,
                 tails=join_names([quote(prep.node_name(t)) for t in sorted(tails, key=lambda n: name_order(prep, n))]))
            for rel, tails in sorted(by_rel.items())]


def reverse_sentences(prep: Prep, tail: int, edges: list) -> list:
    """Sentences for triples with this tail: one per triple (design 4.1).
    edges: [(head node_idx, rel_idx)]. Relations in rel_idx order, heads in name order."""
    tail_name = quote(prep.node_name(tail))
    return [fill(prep.relations[rel].reverse_sentence, tail=tail_name, head=quote(prep.node_name(head)))
            for head, rel in sorted(edges, key=lambda e: (e[1], name_order(prep, e[0])))]


def entity_rng(seed: int, kind: str, entity_id: str) -> random.Random:
    """Design 4.3: one generator per entity, seeded by the string "<seed>:<kind>:<original ID>".
    A str seed does not depend on PYTHONHASHSEED, the processing order or other entities."""
    return random.Random(f"{seed}:{kind}:{entity_id}")


def pick(candidates: list, cap: int, rng: random.Random) -> list:
    """Design 4.3: candidates come already sorted. Up to `cap` of them: all, in that order, when
    there are no more than `cap`; otherwise rng.sample, in the order sample returns."""
    if len(candidates) <= cap:
        return list(candidates)
    return rng.sample(candidates, cap)


def times_of(prep: Prep, user: int, item: int, n: int) -> list:
    """The timestamps of a train pair's n reviews (vehicle_market rolling design 4.1). The newest-first
    selection and the user window need one for every review."""
    times = prep.pair_times.get((user, item), [])
    if not n or len(times) != n or any(isinstance(t, bool) or not isinstance(t, (int, float)) for t in times):
        raise PrepError(f"user {prep.user_ids[user]}, item {prep.item_ids[item]}: 리뷰 시각(timestamp)이 없어 "
                        f"최근 순(selection recent)이나 기간(user_window_days)으로 고를 수 없습니다")
    return times


def newest_first(times: list, rng: random.Random) -> list:
    """Vehicle_market rolling design 4.1: the positions of `times`, newest first. Equal times come in an order
    shuffled by the entity's own generator (design 4.3), so a tie never favours the IDs that sort first."""
    order = list(range(len(times)))
    rng.shuffle(order)
    return sorted(order, key=lambda k: -times[k])


# ---------------------------------------------------------------- item raw profiles

def review_units(prep: Prep, item: int) -> list:
    """Design 5.1: every review on a train pair of this item is one candidate, sorted by
    (the reviewer's user_id, position in that pair's reviews list). Only the text is used."""
    pairs = sorted(prep.item_reviews.get(item, []), key=lambda e: prep.user_ids[e[0]])
    return [text for _, texts in pairs for text in texts]


def review_unit_times(prep: Prep, item: int) -> list:
    """The timestamps of review_units(prep, item), in the same order."""
    pairs = sorted(prep.item_reviews.get(item, []), key=lambda e: prep.user_ids[e[0]])
    return [t for user, texts in pairs for t in times_of(prep, user, item, len(texts))]


REVIEW_HEAD = "Some users say: "


def item_raw_parts(prep: Prep, item: int, forward: list, reverse: list, seed: int, review_cap: int,
                   selection: str = "random", kg_sentences: bool = True) -> tuple:
    """Design 5.1: the sentences (forward, then reverse) and the picked reviews of one item.
    forward: [(rel_idx, tail)] of triples with this item as head (item -> aux, item -> item).
    reverse: [(head item, rel_idx)] of item -> item triples with this item as tail.
    Vehicle_market rolling design 4.1: selection recent takes the review_cap newest reviews, newest first.
    3.5: kg_sentences False leaves the sentences out (the ablation without the knowledge graph)."""
    sentences = []
    if kg_sentences:
        sentences = forward_sentences(prep, item, forward) + reverse_sentences(prep, item, reverse)
    rng = entity_rng(seed, "item", prep.item_ids[item])
    units = review_units(prep, item)
    if selection == "recent":
        reviews = [units[k] for k in newest_first(review_unit_times(prep, item), rng)[:review_cap]] if units else []
    else:
        reviews = pick(units, review_cap, rng)
    if not sentences and not reviews:
        if not kg_sentences:
            raise PrepError(f"item {prep.item_ids[item]}: 지식 그래프 문장을 빼면(item_kg_sentences false) train "
                            f"리뷰가 없어 프로필을 만들 수 없습니다")
        # every item is in at least one triple (spec required condition 1, preprocessing 5.5)
        raise PrepError(f"item {prep.item_ids[item]}: 트리플도 train 리뷰도 없어 프로필을 만들 수 없습니다")
    return sentences, reviews


def append_reviews(text: str, reviews: list, spans: list) -> str:
    """text + `'<r1>', '<r2>'`. Reviews are used as they are: no cutting, quotes kept. Each review's
    [start, end) inside its quotes is appended to spans (review_spans, for design 6.4 rule 3)."""
    for k, review in enumerate(reviews):
        text += (", " if k else "") + "'"
        spans.append([len(text), len(text) + len(review)])
        text += review + "'"
    return text


def assemble(sentences: list, reviews: list) -> tuple:
    """Design 5.1 layout: the sentences, then `Some users say: '<r1>', '<r2>'`, joined by one space.
    Returns the text and its review_spans, so the LLM stage can trim reviews (design 6.4 rule 3)."""
    text = " ".join(sentences)
    spans = []
    if reviews:
        text = append_reviews(text + (" " if text else "") + REVIEW_HEAD, reviews, spans)
    return text, spans


def item_raw_profile(prep: Prep, item: int, forward: list, reverse: list, seed: int, review_cap: int,
                     selection: str = "random", kg_sentences: bool = True) -> str:
    """Design 5.1: one item's raw profile text."""
    return assemble(*item_raw_parts(prep, item, forward, reverse, seed, review_cap, selection, kg_sentences))[0]


def build_item_raw_profiles(prep: Prep, seed: int, review_cap: int, with_spans: bool = False,
                            selection: str = "random", kg_sentences: bool = True) -> list:
    """Item raw profile texts, or (text, review_spans) pairs with with_spans, indexed by item_idx."""
    forward = [[] for _ in range(prep.n_items)]
    reverse = [[] for _ in range(prep.n_items)]
    for head, rel, tail in prep.kg:
        if prep.is_item(head):
            forward[head].append((rel, tail))
            if prep.is_item(tail):
                reverse[tail].append((head, rel))
    profiles = [assemble(*item_raw_parts(prep, i, forward[i], reverse[i], seed, review_cap, selection, kg_sentences))
                for i in range(prep.n_items)]
    return profiles if with_spans else [text for text, _ in profiles]


# ---------------------------------------------------------------- aux raw profiles

def aux_head(prep: Prep, aux: int, items_word: str = DEFAULT_AUX_ITEMS_WORD) -> str:
    """Design 5.2: the author's head sentence. items_word comes from the domain file (generalization
    design 4.1); its default "works" keeps the authors' sentence."""
    return f"Entity name {quote(prep.aux_names[aux])} is associated with the following {items_word}:"


def aux_edges(prep: Prep) -> tuple:
    """Per aux_idx: links {item: [rel_idx, ...]} from item -> aux triples with this aux as tail, forward
    [(rel_idx, tail aux node)] and reverse [(head aux node, rel_idx)] from aux -> aux triples.
    aux -> item triples are not allowed by the spec and are not read."""
    n_aux = len(prep.aux_names)
    links = [{} for _ in range(n_aux)]
    forward = [[] for _ in range(n_aux)]
    reverse = [[] for _ in range(n_aux)]
    for head, rel, tail in prep.kg:
        if prep.is_item(tail):
            continue
        aux = tail - prep.n_items
        if prep.is_item(head):
            links[aux].setdefault(head, []).append(rel)
        else:
            forward[head - prep.n_items].append((rel, tail))
            reverse[aux].append((head, rel))
    return links, forward, reverse


def aux_raw_profile(prep: Prep, aux: int, links: dict, forward: list, reverse: list, item_profiles: list,
                    seed: int, item_cap: int, items_word: str = DEFAULT_AUX_ITEMS_WORD) -> str:
    """Design 5.2 / 5.3: one aux's raw profile.

    - the head sentence (with items_word, generalization design 4.1), then one line per picked item:
      "- " + the reverse sentences of every relation
      linking that item to this aux (rel_idx order) + " " + the item's LLM profile, used as it is
    - items: the distinct items pointing to this aux, sorted by item_id; at most item_cap of them, picked
      with the aux's own generator (design 4.3)
    - aux -> aux sentences, forward (this aux as head) then reverse (as tail), as one paragraph on a last line
    links: {item: [rel_idx]}; forward: [(rel_idx, tail aux node)]; reverse: [(head aux node, rel_idx)]."""
    node = prep.n_items + aux
    candidates = sorted(links, key=lambda item: prep.item_ids[item])
    if not candidates:
        # every aux is the tail of an item -> aux triple (spec required condition 2, preprocessing 5.4)
        raise PrepError(f"aux {prep.aux_ids[aux]}: 연결된 아이템이 없어 프로필을 만들 수 없습니다")
    lines = [aux_head(prep, aux, items_word)]
    for item in pick(candidates, item_cap, entity_rng(seed, "aux", prep.aux_ids[aux])):
        sentences = reverse_sentences(prep, node, [(item, rel) for rel in links[item]])
        lines.append("- " + " ".join(sentences) + " " + item_profiles[item])
    aux_sentences = forward_sentences(prep, node, forward) + reverse_sentences(prep, node, reverse)
    if aux_sentences:
        lines.append(" ".join(aux_sentences))
    return "\n".join(lines)


def build_aux_raw_profiles(prep: Prep, item_profiles: list, seed: int, item_cap: int,
                           items_word: str = DEFAULT_AUX_ITEMS_WORD, edges: tuple | None = None) -> list:
    """Aux raw profile texts indexed by aux_idx. item_profiles: the item LLM profile texts by item_idx. edges:
    aux_edges(prep), when the caller has them already."""
    links, forward, reverse = edges or aux_edges(prep)
    return [aux_raw_profile(prep, a, links[a], forward[a], reverse[a], item_profiles, seed, item_cap, items_word)
            for a in range(len(prep.aux_names))]


# ---------------------------------------------------------------- user raw profiles

USER_HEAD = "User's interacted items are:"   # design 5.4, the author's phrases (improvements 4.9)
USER_COMMENTS = " User comments "


def user_pairs(prep: Prep) -> list:
    """Per user_idx: {item: [own review text, ...]} of the user's train pairs. prep.item_reviews holds every
    train pair and only those (load_prep), so valid / test items never reach a user profile (design 5.4)."""
    pairs = [{} for _ in prep.user_ids]
    for item, entries in prep.item_reviews.items():
        for user, texts in entries:
            pairs[user][item] = texts
    return pairs


def user_reviews(texts: list, mode: str) -> list:
    """Design 5.4 user_review_mode. all: every own review of the pair, in list order. none: no reviews
    (vehicle_market rolling design 3.5)."""
    if mode == "all":
        return list(texts)
    if mode == "none":
        return []
    raise ValueError(f"user_review_mode {mode!r}는 구현되지 않았습니다")   # load_settings allows only USER_REVIEW_MODES


DAY = 86400   # seconds; user_window_days counts in days of the timestamps (Unix seconds)


def user_selection(prep: Prep, user: int, pairs: dict, seed: int, item_cap: int, selection: str = "random",
                   window_days: int = 0) -> tuple:
    """Which train items a user raw profile shows, in order, with which own reviews of each.
    Returns ([(item, [review text, ...])], number of candidate items before the cap).

    - random (design 5.4): the train items sorted by item_id; at most item_cap, picked with the user's own
      generator (design 4.3); each pair's reviews in list order
    - window_days > 0 (vehicle_market rolling design 4.1): only reviews within window_days before the user's
      own last review count, and only items with such a review. The window ends at each user's last review,
      not at the data's: a user without recent activity (an old quarter user) keeps its last activity
    - recent (4.1): the items newest first (by their newest review counted); ties in an order shuffled by the
      user's generator; at most item_cap; each pair's reviews oldest first, so they read as a timeline
    pairs: {item: [own review text, ...]}."""
    candidates = sorted(pairs, key=lambda item: prep.item_ids[item])
    if not candidates:
        # every user keeps train items after the 5-interaction filter and the split (preprocessing 5.3, 6)
        raise PrepError(f"user {prep.user_ids[user]}: train 아이템이 없어 프로필을 만들 수 없습니다")
    kept = {item: list(range(len(pairs[item]))) for item in candidates}    # positions of the reviews counted
    times = {}
    if selection == "recent" or window_days:
        times = {item: times_of(prep, user, item, len(pairs[item])) for item in candidates}
    if window_days:
        start = max(max(t) for t in times.values()) - window_days * DAY
        kept = {item: [k for k in kept[item] if times[item][k] > start] for item in candidates}
        candidates = [item for item in candidates if kept[item]]
    rng = entity_rng(seed, "user", prep.user_ids[user])
    if selection == "recent":
        newest = [max(times[item][k] for k in kept[item]) for item in candidates]
        picked = [candidates[k] for k in newest_first(newest, rng)[:item_cap]]
        kept = {item: sorted(kept[item], key=lambda k: times[item][k]) for item in picked}
    else:
        picked = pick(candidates, item_cap, rng)
    return [(item, [pairs[item][k] for k in kept[item]]) for item in picked], len(candidates)


def user_raw_profile(prep: Prep, user: int, pairs: dict, item_profiles: list, seed: int, item_cap: int,
                     review_mode: str, selection: str = "random", window_days: int = 0, context: str = "") -> tuple:
    """Design 5.4: one user's raw profile and its review_spans.

    - the head line, then one line per item user_selection picks: "- " + the item's LLM profile (as it is) +
      " User comments '<r1>', '<r2>'" with the user's own reviews of that pair; no reviews, no comments part.
      No item name and no user ID line (design 5.4)
    - context (vehicle_market rolling design 4.2): when not empty, its own lines in front of the head line
    pairs: {item: [own review text, ...]}."""
    shown, _ = user_selection(prep, user, pairs, seed, item_cap, selection, window_days)
    text, spans = (context + "\n" if context else "") + USER_HEAD, []
    for item, texts in shown:
        text += "\n- " + item_profiles[item]
        reviews = user_reviews(texts, review_mode)
        if reviews:
            text = append_reviews(text + USER_COMMENTS, reviews, spans)
    return text, spans


def build_user_raw_profiles(prep: Prep, item_profiles: list, seed: int, item_cap: int, review_mode: str,
                            selection: str = "random", window_days: int = 0, contexts: list | None = None) -> list:
    """(text, review_spans) of every user, indexed by user_idx. contexts: load_user_context's texts."""
    pairs = user_pairs(prep)
    return [user_raw_profile(prep, u, pairs[u], item_profiles, seed, item_cap, review_mode, selection, window_days,
                             contexts[u] if contexts else "")
            for u in range(len(prep.user_ids))]


USER_CONTEXT_FILE = "user_context.csv"   # vehicle_market rolling design 4.2: <domain>/user_context.csv


def load_user_context(path: Path, prep: Prep) -> list:
    """Vehicle_market rolling design 4.2: user_id,text -> the text by user_idx, put in front of the user raw
    profile. Every prep user needs a row (an empty text puts nothing in front); rows of users the prep left
    out are not used. Raises PrepError."""
    try:
        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != ["user_id", "text"]:
                raise PrepError(f"{path.name}의 헤더는 user_id,text여야 합니다: {reader.fieldnames}")
            texts = {}
            for row in reader:
                if row["user_id"] in texts:
                    raise PrepError(f"{path.name}에 같은 user_id가 두 번 있습니다: {row['user_id']}")
                texts[row["user_id"]] = row["text"]
    except FileNotFoundError:
        raise PrepError(f"사용자 문맥 파일이 없습니다 (user_context true): {path}") from None
    missing = [u for u in prep.user_ids if u not in texts]
    if missing:
        raise PrepError(f"{path.name}에 없는 사용자 {len(missing):,}명: {', '.join(missing[:5])}"
                        + (" ..." if len(missing) > 5 else ""))
    return [texts[u] for u in prep.user_ids]

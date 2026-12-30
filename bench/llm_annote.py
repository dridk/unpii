"""Annotate a folder of .txt files with an LLM (qwen3 behind LiteLLM), as JSONL for ``unpii bench``.

    uv run python bench/llm_annote.py notes/ -o silver.jsonl \\
        --url http://litellm.internal --port 4000 --api-key sk-... --model qwen3
    uv run unpii bench silver.jsonl

    # same thing against a local ollama
    uv run python bench/llm_annote.py notes/ -o silver.jsonl \\
        --url http://localhost --port 11434 --model qwen3:latest

Standard library only. The server must speak the OpenAI chat API
(``POST {url}:{port}/v1/chat/completions``): LiteLLM, ollama, vLLM. ``--url``,
``--port``, ``--api-key`` and ``--model`` default to the environment variables
``LLM_URL``, ``LLM_PORT``, ``LLM_API_KEY`` and ``LLM_MODEL``, which keeps the
key out of the shell history.

The texts are sent to that server: use one you are allowed to send them to.
The ``.json`` files and the JSONL hold the raw texts, do not commit them.

One document, one request, one file: ``doc312.txt`` gives ``doc312.json``
(``{"file", "text", "spans"}``), next to it or under ``--json-dir``. Documents
are annotated ``--workers`` at a time. A document that already has its
``.json`` is skipped, so a run that crashed or was stopped resumes where it
was; ``--force`` annotates again. A document that fails (network, unreadable
answer after ``--retries`` tries) has no ``.json`` and is done on the next
run. At the end all the ``.json`` are concatenated into the JSONL, in the
order of the files; if some are missing the JSONL is partial and the exit
code is 1.

The model is asked for the groups of unpii for ``--lang``
(``unpii.groups``), not for character offsets, which a LLM gets wrong: it
returns ``[{"text": "<exact copy>", "label": "<GROUP>"}]`` and the script finds
every occurrence of each text in the document, on word boundaries (``Paul``
does not mark ``Paulette``), longest first. A text that is not in the document
(made up or reworded) is counted as ``not found`` and dropped. Same-label
spans separated only by spaces are merged (first name + last name). Two
habits of the models are undone (``clean``): a title in front of a name
(``Dr Paul Martinez``) and a zip code glued to its city (``87370 Limoges``).

This is a silver reference, not a ground truth: the mistakes of the model show
up as unpii fp/fn. A document longer than the context of the model fails or is
cut by the server (ollama: 4096 tokens by default, see ``OLLAMA_CONTEXT_LENGTH``).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# ── Prompt ───────────────────────────────────────────────────────────────────
# One line per group of the language. A group without a line here is still
# asked for, by its name alone.

GROUP_HELP: dict[str, str] = {
    "PERSON": "nom et prénom d'une personne (patient, proche, soignant), sans le titre : "
    "« Dr Paul Martinez » → « Paul Martinez », « Mme LEROY » → « LEROY ». Initiales comprises.",
    "BIRTH_DATE": "date de naissance, et seulement elle (« née le 07/11/1954 » → « 07/11/1954 »).",
    "DATE": "toute autre date, complète ou partielle : « 04/07/2026 », « 12 mars 2024 », "
    "« janvier 2027 », « le 18/07 ». Pas les durées, les âges ni les heures.",
    "LOCATION": "numéro et nom de rue (« 60 rue Pasteur »), ville, département, région, pays. "
    "La rue et la ville sont deux entités distinctes, le code postal n'en fait pas partie.",
    "ZIP_CODE": "code postal seul (« 87000 »).",
    "PHONE": "numéro de téléphone, de portable ou de fax.",
    "EMAIL": "adresse électronique.",
    "URL": "adresse web.",
    "SSN": "numéro de sécurité sociale (NIR), 13 ou 15 chiffres.",
    "IBAN": "IBAN, numéro de compte bancaire.",
    "NUMBER": "identifiant administratif : IPP, IEP, numéro de séjour, de dossier, de venue, "
    "RPPS, FINESS. Le numéro seul, sans son libellé. Jamais une valeur biologique, une dose ou un score.",
}

PROMPT = """Tu annotes les données identifiantes d'un compte rendu médical.

Relève chaque passage du document qui appartient à l'une de ces catégories :
{groups}

Règles :
- "text" est une copie exacte du passage, caractère pour caractère : même casse, mêmes accents, même ponctuation. Ne corrige rien, ne reformule rien.
- Ne relève que ce qui est écrit dans le document.
- Relève le passage le plus court possible : jamais le libellé ni le titre qui le précède (« Dr », « Pr », « M. », « Mme », « IPP : », « Tél : », « le »), jamais deux catégories dans un même passage (« Brest, le 14 mai 2025 » donne « Brest » et « 14 mai 2025 » ; « 29200 Brest » donne « 29200 » et « Brest »).
- Ne relève pas : les noms d'hôpitaux, de cliniques et de services, les termes médicaux, les médicaments, les noms de maladies ou de scores (Parkinson, Glasgow), les codes de diagnostic ou d'acte (M81.0, E11.9), les âges et les durées (« 90 ans »), les liens de parenté et les fonctions (« fils », « médecin traitant »).
- Un passage qui revient plusieurs fois se relève une seule fois.

Réponds uniquement par un tableau JSON, sans commentaire :
[{{"text": "...", "label": "..."}}]
Si le document ne contient rien à relever, réponds [].

Exemple
Document :
Centre Hospitalier de Cornouaille - Service de Cardiologie
Chef de service : Pr Hervé Kermarrec
Quimper, le 14 mai 2025

Patiente : Mme Jeanne DUBOIS, née le 03/02/1950 (75 ans), IPP : 4412087
12 bis avenue de la Gare, 29200 Brest - Tél : 02 98 11 22 33
Personne de confiance : M. Luc Dubois (fils)
Vue ce jour par le Dr Yann Le Gall pour un diabète de type 2 (E11.9), HbA1c à 7,2 %. Mme DUBOIS sera revue en juin 2025.
Réponse :
[{{"text": "Hervé Kermarrec", "label": "PERSON"}}, {{"text": "Quimper", "label": "LOCATION"}}, {{"text": "14 mai 2025", "label": "DATE"}}, {{"text": "Jeanne DUBOIS", "label": "PERSON"}}, {{"text": "03/02/1950", "label": "BIRTH_DATE"}}, {{"text": "4412087", "label": "NUMBER"}}, {{"text": "12 bis avenue de la Gare", "label": "LOCATION"}}, {{"text": "29200", "label": "ZIP_CODE"}}, {{"text": "Brest", "label": "LOCATION"}}, {{"text": "02 98 11 22 33", "label": "PHONE"}}, {{"text": "Luc Dubois", "label": "PERSON"}}, {{"text": "Yann Le Gall", "label": "PERSON"}}, {{"text": "DUBOIS", "label": "PERSON"}}, {{"text": "juin 2025", "label": "DATE"}}]"""


def build_prompt(groups: list[str]) -> str:
    lines = [f"- {g} : {GROUP_HELP[g]}" if g in GROUP_HELP else f"- {g}" for g in groups]
    return PROMPT.format(groups="\n".join(lines))


# ── Answer of the model → spans ──────────────────────────────────────────────


def parse_entities(answer: str, groups: list[str]) -> list[tuple[str, str]]:
    """``(text, label)`` pairs from the answer of the model, in its order.

    Tolerates a ``<think>`` block, a Markdown fence, text around the array and
    an object wrapping it. Entries with an unknown label or no text are
    dropped. Raises ``ValueError`` when there is no JSON array to read.
    """
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL)
    answer = answer.split("</think>")[-1].strip()  # opening tag eaten by the server
    try:
        data = json.loads(answer)
    except ValueError:
        start, end = answer.find("["), answer.rfind("]")
        if start < 0 or end < start:
            raise ValueError(f"no JSON array in the answer: {answer[:200]!r}") from None
        try:
            data = json.loads(answer[start : end + 1])
        except ValueError as e:
            raise ValueError(f"unreadable JSON in the answer ({e}): {answer[:200]!r}") from None
    if isinstance(data, dict):  # {"entities": [...]}
        data = next((v for v in data.values() if isinstance(v, list)), None)
    if not isinstance(data, list):
        raise ValueError(f"the answer is not a JSON array: {answer[:200]!r}")

    known = set(groups)
    entities: list[tuple[str, str]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        text, label = item.get("text"), item.get("label")
        if not isinstance(text, str) or not isinstance(label, str):
            continue
        text, label = text.strip(), label.strip().upper()
        if text and label in known and (text, label) not in entities:
            entities.append((text, label))
    return entities


TITLE = re.compile(
    r"(?:(?:Docteure?|Professeure?|Monsieur|Madame|Mademoiselle|Ma[iî]tre|Dr|Pr|Mme|Mlle|Mr|Me|M)\b\.?\s*)+(?=\S)",
    re.IGNORECASE,
)
ZIP_CITY = re.compile(r"(\d{5})\s+(\D.*)", re.DOTALL)


def clean(entities: list[tuple[str, str]], groups: list[str]) -> list[tuple[str, str]]:
    """Undo two habits of the models, which the prompt forbids.

    A title in front of a name is removed (``Dr Paul Martinez``), and a zip
    code glued to its city is split (``87370 Saint-Sulpice``), when the
    language has a ``ZIP_CODE`` group.
    """
    cleaned: list[tuple[str, str]] = []
    for text, label in entities:
        parts = [(text, label)]
        if label == "PERSON":
            parts = [(TITLE.sub("", text, count=1) if TITLE.match(text) else text, label)]
        elif label == "LOCATION" and "ZIP_CODE" in groups and (m := ZIP_CITY.fullmatch(text)):
            parts = [(m[1], "ZIP_CODE"), (m[2].strip(), label)]
        cleaned += [part for part in parts if part[0] and part not in cleaned]
    return cleaned


def locate(text: str, entities: list[tuple[str, str]]) -> tuple[list[dict], list[str]]:
    """Spans of every occurrence of each entity in ``text``, and the entities not found.

    Longest entities first, and a place already taken is not taken again:
    ``Paul`` does not cut ``Jean-Paul Martin``. An occurrence must stand on
    word boundaries, and any run of whitespace in the entity matches any run
    of whitespace in the text (the model turns a line break into a space).
    When the model gives two labels to one text, the first one wins.
    """
    taken: list[tuple[int, int]] = []
    spans: list[dict] = []
    missing: list[str] = []
    seen: set[str] = set()
    for entity, label in sorted(entities, key=lambda e: -len(e[0])):  # stable: first label first
        if entity in seen:
            continue
        seen.add(entity)
        pattern = r"\s+".join(re.escape(part) for part in entity.split())
        if entity[0].isalnum():
            pattern = r"(?<!\w)" + pattern
        if entity[-1].isalnum():
            pattern += r"(?!\w)"
        found = False
        for m in re.finditer(pattern, text):
            found = True
            if all(m.end() <= s or m.start() >= e for s, e in taken):
                taken.append(m.span())
                spans.append({"start": m.start(), "end": m.end(), "label": label})
        if not found:
            missing.append(entity)
    return merge_adjacent(text, spans), missing


def merge_adjacent(text: str, spans: list[dict]) -> list[dict]:
    """Join spans of the same label separated only by spaces of one line."""
    merged: list[dict] = []
    for span in sorted(spans, key=lambda s: (s["start"], s["end"])):
        last = merged[-1] if merged else None
        gap = text[last["end"] : span["start"]] if last else ""
        if last and last["label"] == span["label"] and not gap.strip() and "\n" not in gap:
            last["end"] = span["end"]
        else:
            merged.append(span)
    return merged


# ── LLM server ───────────────────────────────────────────────────────────────


class Client:
    """OpenAI chat API of a LiteLLM / ollama / vLLM server."""

    def __init__(self, url: str, port: str | None, api_key: str | None, model: str,
                 think: bool, timeout: float, retries: int) -> None:
        base = url.rstrip("/")
        if "://" not in base:
            base = "http://" + base
        if port:
            scheme, _, rest = base.partition("://")
            host, slash, path = rest.partition("/")
            base = f"{scheme}://{host}:{port}{slash}{path}"
        if not base.endswith("/v1"):
            base += "/v1"
        self.endpoint = base + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.think = think
        self.timeout = timeout
        self.retries = retries
        # vLLM switch for the reasoning of qwen3. Dropped for the rest of the
        # run if the server refuses it; "/no_think" in the prompt remains.
        self.template_kwargs = not think

    def chat(self, system: str, user: str) -> str:
        """Answer of the model. Network errors and 5xx are tried again."""
        if not self.think:
            system += "\n/no_think"
        error: Exception | None = None
        for attempt in range(self.retries):
            if attempt:
                time.sleep(2**attempt)
            try:
                return self._post(system, user)
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:300]
                error = RuntimeError(f"HTTP {e.code}: {detail}")
                if e.code == 400 and self.template_kwargs:
                    self.template_kwargs = False
                elif e.code < 500 and e.code not in (408, 429):
                    break  # wrong key, wrong model: trying again changes nothing
            except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
                error = e
        raise RuntimeError(str(error))

    def _post(self, system: str, user: str) -> str:
        payload: dict = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "stream": False,
        }
        if self.template_kwargs:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(self.endpoint, json.dumps(payload).encode("utf-8"), headers)
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            data = json.load(response)
        content = data["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("empty answer")
        return content


# ── Files ────────────────────────────────────────────────────────────────────


def find_files(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise SystemExit(f"{source}: no such file or directory")
    return sorted(source.rglob("*.txt"))


def read_annotation(path: Path) -> dict | None:
    """The document of a ``.json`` written by this script, ``None`` if it is something else."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(doc, dict) and isinstance(doc.get("text"), str) and isinstance(doc.get("spans"), list):
        return doc
    return None


def annotate(client: Client, system: str, groups: list[str], text: str) -> tuple[list[dict], list[str]]:
    """Spans of one document and the entities of the model that are not in it.

    An answer that cannot be read is asked again, ``client.retries`` times in all.
    """
    if not text.strip():
        return [], []
    error: Exception | None = None
    for _ in range(client.retries):
        try:
            return locate(text, clean(parse_entities(client.chat(system, text), groups), groups))
        except ValueError as e:
            error = e
    raise RuntimeError(str(error))


def main() -> int:
    env = os.environ.get
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path, help="folder of .txt files (searched recursively) or one .txt file")
    parser.add_argument("-o", "--output", required=True, type=Path, help="JSONL file to write")
    parser.add_argument("--url", default=env("LLM_URL"), help="URL of the server, e.g. http://litellm.internal (default: $LLM_URL)")
    parser.add_argument("--port", default=env("LLM_PORT"), help="port of the server (default: $LLM_PORT, else the one of the URL)")
    parser.add_argument("--api-key", default=env("LLM_API_KEY"), help="API key (default: $LLM_API_KEY)")
    parser.add_argument("--model", default=env("LLM_MODEL"), help="model name, e.g. qwen3 (default: $LLM_MODEL)")
    parser.add_argument("--json-dir", type=Path, default=None,
                        help="folder for the per-document .json files (default: next to each .txt)")
    parser.add_argument("--workers", type=int, default=4, help="requests in parallel (default: 4)")
    parser.add_argument("--lang", default="fr", help="language whose unpii groups are asked for (default: fr)")
    parser.add_argument("--force", action="store_true", help="annotate again the documents that have a .json")
    parser.add_argument("--think", action="store_true", help="let the model reason before it answers (slower)")
    parser.add_argument("--limit", type=int, default=None, help="max documents")
    parser.add_argument("--encoding", default="utf-8", help="encoding of the .txt files (default: utf-8)")
    parser.add_argument("--timeout", type=float, default=120, help="seconds allowed to one request (default: 120)")
    parser.add_argument("--retries", type=int, default=3, help="tries per request and per unreadable answer (default: 3)")
    args = parser.parse_args()

    if not args.url:
        parser.error("--url (or LLM_URL) is required")
    if not args.model:
        parser.error("--model (or LLM_MODEL) is required")
    if args.workers < 1 or args.retries < 1:
        parser.error("--workers and --retries must be at least 1")

    files = find_files(args.input)[: args.limit]
    if not files:
        raise SystemExit(f"{args.input}: no .txt file found")
    root = args.input if args.input.is_dir() else args.input.parent

    import unpii

    try:
        groups = unpii.groups(args.lang)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    system = build_prompt(groups)
    client = Client(args.url, args.port, args.api_key, args.model, args.think, args.timeout, args.retries)

    def json_path(path: Path) -> Path:
        if args.json_dir is None:
            return path.with_suffix(".json")
        return (args.json_dir / path.relative_to(root)).with_suffix(".json")

    # What is left to do. A .json that is not ours is never overwritten.
    todo: list[tuple[Path, str]] = []
    failed: dict[Path, str] = {}
    for path in files:
        text = path.read_text(encoding=args.encoding)
        target = json_path(path)
        if target.exists():
            doc = read_annotation(target)
            if doc is None:
                failed[path] = f"{target} exists and is not an annotation: use --json-dir"
                continue
            if not args.force and doc["text"] == text:
                continue
        todo.append((path, text))

    log = sys.stderr
    print(f"{len(files)} documents, {len(files) - len(todo) - len(failed)} already annotated, "
          f"{len(todo)} to annotate with {args.model} at {client.endpoint}", file=log)
    for path, reason in failed.items():
        print(f"{path}: {reason}", file=log)

    lock = threading.Lock()
    not_found = 0

    def work(path: Path, text: str) -> None:
        nonlocal not_found
        spans, missing = annotate(client, system, groups, text)
        doc = {"file": str(path.relative_to(root)), "text": text, "spans": spans}
        target = json_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, target)  # never a half-written .json
        with lock:
            not_found += len(missing)

    interrupted = False
    pool = ThreadPoolExecutor(max_workers=args.workers)
    futures = {pool.submit(work, path, text): path for path, text in todo}
    try:
        for done, future in enumerate(as_completed(futures), 1):
            path = futures[future]
            try:
                future.result()
            except Exception as e:  # noqa: BLE001 - one document must not stop the others
                failed[path] = str(e)
                print(f"\r{path}: {e}", file=log)
            print(f"\r{done}/{len(todo)}", end="", file=log, flush=True)
    except KeyboardInterrupt:
        interrupted = True
        print("\ninterrupted: waiting for the requests in progress", file=log)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if todo:
        print(file=log)

    # Concatenate what exists, in the order of the files.
    n_docs = n_spans = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for path in files:
            doc = read_annotation(json_path(path)) if path not in failed else None
            if doc is None:
                continue
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
            n_docs += 1
            n_spans += len(doc["spans"])

    print(f"{n_docs}/{len(files)} documents, {n_spans} spans written to {args.output}"
          + (f" ({not_found} entities of the model not found in their document)" if not_found else ""))
    if n_docs < len(files):
        why = "interrupted" if interrupted else f"{len(failed)} failed"
        print(f"{len(files) - n_docs} documents missing ({why}): run the same command again to finish", file=log)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

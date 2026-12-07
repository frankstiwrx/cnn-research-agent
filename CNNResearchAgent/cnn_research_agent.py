#!/usr/bin/env python3
"""CNN Research Agent — busca bibliográfica e triagem de métricas CIFAR-10.
Python 3.10+. Biblioteca padrão; leitura de PDF opcional: pip install pypdf.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import tarfile
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

DATASET_PAGE = "https://cave.cs.toronto.edu/kriz/cifar.html"
DATASET_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
DATASET_MD5 = "c32a1d4ab5d03f1284b67883e8d87530"
MODELS = {
    "Wide ResNet": r"\b(?:wide[ -]?resnet(?:[ -]?\d+(?:[ -]\d+)?)?|wrn(?:[ -]?\d+(?:[ -]\d+)?)?)\b",
    "ResNet": r"\bresnet(?:[ -]?\d+)?\b|\bresidual networks?\b",
    "ResNeXt": r"\bresnext(?:[ -]?\d+)?\b",
    "DenseNet": r"\bdensenet(?:[ -]?\d+)?\b",
    "VGG": r"\bvgg(?:[ -]?\d+)?\b",
    "EfficientNet": r"\befficientnet(?:[ -]?b\d+)?\b",
    "MobileNet": r"\bmobilenet(?:[ -]?v\d+)?\b",
    "AlexNet": r"\balexnet\b",
    "GoogLeNet": r"\bgooglenet\b",
    "Inception": r"\binception(?:[ -]?v\d+)?\b",
    "ConvNeXt": r"\bconvnext\b",
    "CNN": r"\bcnn[s]?\b|\bconvolutional neural networks?\b",
}
CIFAR = re.compile(r"\bCIFAR[\s-]?10\b(?!\s*[/-]\s*(?:C|P|100)\b)", re.I)
OTHER = re.compile(
    r"\bCIFAR[\s-]?100\b|\bCIFAR[\s-]?10\s*[-/]\s*(?:C|P|100)\b|\b(?:ImageNet|SVHN|MNIST|STL-10|TinyImageNet|CIFAR-10\.1|CIFAR-10\.2)\b",
    re.I,
)
NUM = r"(\d{1,3}(?:\.\d+)?)\s*(?:%|percent\b)"
METRICS = {
    "acuracia": [
        rf"\b(?:test\s+|classification\s+|top[- ]?1\s+)?accuracy\s*(?:of|is|was|=|:|reaches|at|to)?\s*{NUM}",
        rf"{NUM}\s+(?:test\s+|classification\s+|top[- ]?1\s+)?accuracy\b",
    ],
    "erro": [
        rf"\b(?:test\s+|classification\s+|top[- ]?1\s+)?error(?:\s+rate)?\s*(?:of|is|was|=|:|at|to)?\s*{NUM}",
        rf"{NUM}\s+(?:test\s+|classification\s+|top[- ]?1\s+)?error(?:\s+rate)?\b",
    ],
}
FIELDS = [
    "arquitetura",
    "variante_mencionada",
    "metrica",
    "valor_percentual",
    "acuracia_equivalente_pct",
    "particao",
    "aumento_dados",
    "pre_treinamento",
    "origem",
    "pagina_pdf",
    "artigo",
    "ano",
    "doi",
    "url",
    "evidencia",
    "status",
]


def clean(s):
    return re.sub(
        r"\s+",
        " ",
        (s or "").translate(
            str.maketrans({"–": "-", "—": "-", "−": "-", "\u00ad": ""})
        ),
    ).strip()


def fetch(url, params=None, max_bytes=25_000_000):
    if params:
        url += "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "CNN-Research-Agent/0.1 (academic research prototype)",
            "Accept": "*/*",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as r:
        data = r.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("Resposta excede o limite de tamanho.")
    return data


def openalex(query, limit):
    params = {
        "search": query,
        "per_page": limit,
        "select": "id,doi,display_name,publication_year,abstract_inverted_index,primary_location,open_access",
    }
    if os.environ.get("OPENALEX_API_KEY"):
        params["api_key"] = os.environ["OPENALEX_API_KEY"]
    data = json.loads(fetch("https://api.openalex.org/works", params))
    for x in data.get("results", []):
        inv = x.get("abstract_inverted_index") or {}
        positions = sorted((pos, word) for word, ps in inv.items() for pos in ps)
        location = x.get("primary_location") or {}
        yield {
            "titulo": clean(x.get("display_name")),
            "ano": x.get("publication_year"),
            "doi": x.get("doi") or "",
            "url": location.get("landing_page_url") or x.get("doi") or x.get("id"),
            "resumo": clean(" ".join(word for _, word in positions)),
            "fonte": "OpenAlex",
            "pdf_arxiv": "",
        }


def arxiv(query, limit):
    # Uma consulta por execução; respeita o intervalo recomendado entre chamadas.
    words = re.findall(r"[\w-]+", query, re.UNICODE)
    extras = " ".join(words[:20]).replace("CIFAR-10", "").strip()
    search = '(abs:"CIFAR-10" OR ti:"CIFAR-10")'
    if extras:
        # Busca palavras adicionais sem transformar a consulta em sintaxe arbitrária.
        search += (
            " AND (" + " OR ".join('all:"' + w + '"' for w in extras.split()) + ")"
        )
    root = ET.fromstring(
        fetch(
            "https://export.arxiv.org/api/query",
            {
                "search_query": search,
                "start": 0,
                "max_results": limit,
                "sortBy": "relevance",
            },
        )
    )
    ns = {"a": "http://www.w3.org/2005/Atom", "ar": "http://arxiv.org/schemas/atom"}
    for entry in root.findall("a:entry", ns):
        url = entry.findtext("a:id", "", ns).replace("http://", "https://")
        ident = url.split("/abs/", 1)[-1]
        pdf = (
            "https://arxiv.org/pdf/" + ident
            if re.fullmatch(r"(?:[\w.-]+/)?\d{4,7}(?:\.\d{4,5})?(?:v\d+)?", ident)
            else ""
        )
        yield {
            "titulo": clean(entry.findtext("a:title", "", ns)),
            "ano": entry.findtext("a:published", "", ns)[:4],
            "doi": entry.findtext("ar:doi", "", ns),
            "url": url,
            "resumo": clean(entry.findtext("a:summary", "", ns)),
            "fonte": "arXiv",
            "pdf_arxiv": pdf,
        }


def title_key(s):
    return re.sub(
        r"[^a-z0-9]",
        "",
        unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower(),
    )


def search_papers(query, limit):
    articles = {}
    for provider in (arxiv, openalex):
        print(f"Consultando {provider.__name__}...")
        try:
            for item in provider(query, limit):
                key = title_key(item["titulo"])
                if not key:
                    continue
                if key in articles:
                    old = articles[key]
                    for field in ("doi", "resumo", "pdf_arxiv"):
                        if not old[field]:
                            old[field] = item[field]
                    old["fonte"] += " + " + item["fonte"]
                else:
                    articles[key] = item
        except (OSError, ValueError, ET.ParseError) as exc:
            print(f"  Fonte indisponível: {exc}")
    return list(articles.values())


def architectures(text):
    found = []
    for name, pattern in MODELS.items():
        matches = re.findall(pattern, text, re.I)
        if name == "ResNet" and re.search(MODELS["Wide ResNet"], text, re.I):
            remaining = re.sub(MODELS["Wide ResNet"], "", text, flags=re.I)
            matches = re.findall(pattern, remaining, re.I)
        if matches:
            found.append((name, ", ".join(dict.fromkeys(matches))))
    return [x for x in found if x[0] != "CNN"] or found


def extract(article, text, origin="resumo", page=""):
    rows = []
    # Não divide os pontos decimais. Cada candidato precisa de evidência local.
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n\s*\n", text):
        sentence = clean(sentence)
        if not CIFAR.search(sentence) or OTHER.search(sentence):
            continue
        if re.search(
            r"\b(?:improvement|increase|decrease|reduction|relative|respectively|baseline|compared|versus|robust|adversarial|corruption|drop|gain|training accuracy|validation accuracy|training error|validation error)\b",
            sentence,
            re.I,
        ):
            continue
        models = architectures(sentence)
        if not models:
            # O título só é usado quando nomeia uma arquitetura sem alternativas.
            models = architectures(article["titulo"])
        if len(models) != 1 or models[0][0] == "CNN":
            continue
        matched = []
        for metric, patterns in METRICS.items():
            for pattern in patterns:
                matched.extend(
                    (metric, float(m.group(1)))
                    for m in re.finditer(pattern, sentence, re.I)
                )
        matched = list(dict.fromkeys(matched))
        if len(matched) != 1 or not 0 <= matched[0][1] <= 100:
            continue
        metric, value = matched[0]
        # Rejeita sentenças que contêm mais de um percentual distinto.
        if len(set(re.findall(NUM, sentence, re.I))) > 1:
            continue
        part = (
            "teste mencionado"
            if re.search(r"\btest(?:ing)?\b", sentence, re.I)
            else "não informado"
        )
        rows.append(
            dict(
                zip(
                    FIELDS,
                    [
                        models[0][0],
                        models[0][1],
                        metric,
                        value,
                        round(100 - value, 4) if metric == "erro" else value,
                        part,
                        "não verificado",
                        "não verificado",
                        origin,
                        page,
                        article["titulo"],
                        article["ano"],
                        article["doi"],
                        article["url"],
                        sentence,
                        "candidato — revisar artigo e protocolo",
                    ],
                )
            )
        )
    return rows


def pdf_pages(article):
    from pypdf import PdfReader

    data = fetch(article["pdf_arxiv"])
    reader = PdfReader(io.BytesIO(data))
    for number, page in enumerate(reader.pages, 1):
        yield number, page.extract_text() or ""


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=fields, delimiter=";", extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def run(query, limit, pdf_limit, output):
    output.mkdir(parents=True, exist_ok=True)
    if not CIFAR.search(query):
        query = "CIFAR-10 " + query
    articles = search_papers(query, limit)
    rows = []
    downloaded = 0
    pdf_failures = 0
    if pdf_limit:
        try:
            import pypdf  # noqa: F401
        except ImportError:
            print("PDF desativado: instale pypdf com python -m pip install pypdf")
            pdf_limit = 0
    for article in articles:
        rows.extend(extract(article, article["resumo"]))
        if downloaded < pdf_limit and article["pdf_arxiv"]:
            downloaded += 1
            print(f'Lendo PDF {downloaded}/{pdf_limit}: {article["titulo"][:90]}')
            try:
                for page, txt in pdf_pages(article):
                    rows.extend(extract(article, txt, "PDF arXiv", page))
            except Exception as exc:
                pdf_failures += 1
                print(f"  PDF indisponível: {exc}")
            time.sleep(3)
    unique = {}
    for r in rows:
        key = (
            r["artigo"],
            r["arquitetura"],
            r["metrica"],
            r["valor_percentual"],
            r["evidencia"],
        )
        unique[key] = r
    rows = sorted(
        unique.values(),
        key=lambda r: (r["arquitetura"], -r["acuracia_equivalente_pct"]),
    )
    write_csv(
        output / "artigos.csv",
        articles,
        ["titulo", "ano", "doi", "url", "fonte", "resumo", "pdf_arxiv"],
    )
    write_csv(output / "comparacao.csv", rows, FIELDS)
    (output / "resultado.json").write_text(
        json.dumps(
            {
                "consulta": query,
                "dataset": DATASET_PAGE,
                "artigos": articles,
                "candidatos": rows,
                "pdfs_tentados": downloaded,
                "pdfs_com_falha": pdf_failures,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n{len(articles)} artigos encontrados; {len(rows)} candidatos a métricas.")
    for r in rows[:30]:
        print(
            f"{r['arquitetura']:15} {r['acuracia_equivalente_pct']:6.2f}% | {r['particao']} | {r['artigo'][:75]}"
        )
    if not rows:
        print(
            "Nenhuma métrica inequívoca extraída. Consulte artigos.csv ou ative --pdf."
        )
    print(
        "As métricas são candidatos, não um ranking validado. Verifique metodologia, variante e conjunto de teste."
    )
    print(f"Arquivos em: {output.resolve()}")


def dataset(output):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "cifar-10-binary.tar.gz"

    def checksum(p):
        h = hashlib.md5()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    if not path.exists() or checksum(path) != DATASET_MD5:
        print("Baixando CIFAR-10 oficial (aprox. 162 MB)...")
        temp = path.with_suffix(".part")
        try:
            with urllib.request.urlopen(DATASET_URL, timeout=60) as response, temp.open(
                "wb"
            ) as f:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    f.write(chunk)
            if checksum(temp) != DATASET_MD5:
                raise ValueError("MD5 não corresponde ao publicado no site oficial.")
            temp.replace(path)
        finally:
            if temp.exists():
                temp.unlink()
    counts = Counter()
    # Lê o arquivo de teste diretamente do tar, sem extrair arquivos ou desserializar pickle.
    with tarfile.open(path, "r:gz") as tar:
        member = next(
            m
            for m in tar.getmembers()
            if m.isfile() and m.name.endswith("/test_batch.bin")
        )
        with tar.extractfile(member) as f:
            while True:
                record = f.read(3073)
                if not record:
                    break
                if len(record) != 3073 or record[0] > 9:
                    raise ValueError("Registro inválido no dataset.")
                counts[record[0]] += 1
    names = [
        "airplane",
        "automobile",
        "bird",
        "cat",
        "deer",
        "dog",
        "frog",
        "horse",
        "ship",
        "truck",
    ]
    assert counts == Counter(
        {i: 1000 for i in range(10)}
    ), "Distribuição de teste inesperada."
    result = {
        "fonte": DATASET_PAGE,
        "md5": DATASET_MD5,
        "total_teste": sum(counts.values()),
        "classes": {name: counts[i] for i, name in enumerate(names)},
    }
    (output / "cifar10_teste.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


def self_test():
    a = {
        "titulo": "Evaluation of ResNet-56",
        "ano": 2020,
        "doi": "",
        "url": "https://example.org",
    }
    assert (
        extract(a, "ResNet-56 achieved a test accuracy of 94.5% on CIFAR-10.")[0][
            "acuracia_equivalente_pct"
        ]
        == 94.5
    )
    assert (
        extract(a, "ResNet-56 achieved a test error of 5.5% on CIFAR-10.")[0][
            "acuracia_equivalente_pct"
        ]
        == 94.5
    )
    assert not extract(
        a, "ResNet-56 achieved 94.5% accuracy on CIFAR-10 and 70% on CIFAR-100."
    )
    assert not extract(a, "ResNet-56 and VGG achieved 94.5% accuracy on CIFAR-10.")
    assert not extract(
        a, "ResNet-56 achieved a training accuracy of 94.5% on CIFAR-10."
    )
    assert not extract(a, "ResNet-56 achieved 94.5% accuracy on CIFAR-10-C.")
    assert not extract(a, "ResNet-56 improved accuracy by 5% on CIFAR-10.")
    assert architectures("Wide ResNet-28-10") == [("Wide ResNet", "Wide ResNet-28-10")]
    print("8 testes locais de extração passaram (dados sintéticos).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "consulta",
        nargs="?",
        default="CNN image classification ResNet DenseNet VGG EfficientNet",
    )
    parser.add_argument(
        "--limite", type=int, default=15, help="Resultados por fonte (1–100)"
    )
    parser.add_argument(
        "--pdf",
        type=int,
        default=0,
        help="Quantidade máxima de PDFs arXiv para ler; requer pypdf",
    )
    parser.add_argument("--saida", type=Path, default=Path("resultados"))
    parser.add_argument(
        "--dataset",
        action="store_true",
        help="Baixa e verifica o CIFAR-10 e conta as classes de teste",
    )
    parser.add_argument(
        "--teste", action="store_true", help="Executa testes locais, sem internet"
    )
    args = parser.parse_args()
    if not 1 <= args.limite <= 100 or not 0 <= args.pdf <= 20:
        parser.error("Use --limite de 1 a 100 e --pdf de 0 a 20.")
    if args.teste:
        self_test()
    elif args.dataset:
        dataset(args.saida)
    else:
        run(args.consulta, args.limite, args.pdf, args.saida)


if __name__ == "__main__":
    main()

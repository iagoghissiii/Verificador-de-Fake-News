CATEGORIES = {
    "Tecnologia": {
        "keywords": [
            "tecnologia", "tech", "software", "inteligência artificial", "ia",
            "computador", "digital", "internet", "cibernético", "aplicativo", "dados",
            "robô", "smartphone", "celular", "startup", "programação", "algoritmo",
            "nuvem", "blockchain", "criptomoeda", "bitcoin", "chip", "gpu", "5g",
            "hacker", "ransomware", "apple", "google", "microsoft", "meta", "amazon",
            "openai", "samsung", "elon musk", "spacex", "tesla",
        ],
        "color": "#3b82f6",
    },
    "Política": {
        "keywords": [
            "governo", "presidente", "eleição", "senado", "congresso", "voto",
            "política", "ministro", "partido", "parlamento", "legislação", "campanha",
            "diplomacia", "palácio", "lula", "bolsonaro", "câmara", "deputado",
            "senador", "stf", "tse", "planalto", "governador", "prefeito",
            "constituição", "impeachment", "reforma", "emenda", "pec", "mp ",
        ],
        "color": "#8b5cf6",
    },
    "Saúde": {
        "keywords": [
            "saúde", "hospital", "vacina", "vírus", "doença", "médico", "pandemia",
            "câncer", "remédio", "tratamento", "paciente", "cirurgia", "medicina",
            "clínica", "sus", "anvisa", "covid", "gripe", "dengue", "infecção",
            "epidemia", "surto", "sintoma", "diagnóstico", "farmácia", "leito",
            "uti", "emergência", "plano de saúde",
        ],
        "color": "#10b981",
    },
    "Segurança": {
        "keywords": [
            "crime", "polícia", "prisão", "assassinato", "segurança", "ameaça",
            "hack", "terrorismo", "tiro", "roubo", "investigação", "pf ", "pcrj",
            "fraude", "golpe", "presídio", "tráfico", "explosão", "suspeito",
            "vítima", "tribunal", "juiz", "condenado", "sequestro", "milícia",
            "operação policial", "delegacia", "penitenciária",
        ],
        "color": "#f59e0b",
    },
    "Guerras": {
        "keywords": [
            "guerra", "militar", "exército", "ataque", "bomba", "soldado",
            "conflito", "míssil", "ucrânia", "rússia", "israel", "gaza", "tropas",
            "arma", "defesa", "invasão", "cessar-fogo", "battlefield", "drone",
            "baixas", "refugiado", "otan", "nato", "golpe de estado", "fronteira",
        ],
        "color": "#ef4444",
    },
    "Economia": {
        "keywords": [
            "economia", "mercado", "bolsa", "inflação", "pib", "comércio",
            "financeiro", "banco", "taxa de juros", "recessão", "investimento",
            "câmbio", "dólar", "real", "petróleo", "preço", "orçamento", "dívida",
            "fmi", "banco mundial", "receita", "lucro", "selic", "ipca", "igp",
            "exportação", "importação", "balança comercial", "desemprego",
        ],
        "color": "#f97316",
    },
    "Ciência": {
        "keywords": [
            "ciência", "pesquisa", "estudo", "descoberta", "espaço", "nasa",
            "clima", "meio ambiente", "planeta", "espécie", "evolução",
            "física", "química", "biologia", "gene", "dna", "quântico",
            "telescópio", "fóssil", "experimento", "avanço científico",
            "asteroide", "oceano", "geleira", "co2", "carbono", "aquecimento global",
        ],
        "color": "#06b6d4",
    },
    "Esportes": {
        "keywords": [
            "futebol", "basquete", "olimpíadas", "campeonato", "jogador",
            "time", "liga", "torneio", "partida", "gol", "fifa", "nba",
            "tênis", "golfe", "atleta", "técnico", "placar", "transferência",
            "copa do mundo", "medalha", "fórmula 1", "f1", "flamengo",
            "corinthians", "palmeiras", "são paulo", "vasco", "botafogo",
            "seleção brasileira", "cbf", "brasileirão",
        ],
        "color": "#84cc16",
    },
}


def categorize(text: str) -> dict:
    text_lower = text.lower()
    scores = {
        name: sum(1 for kw in data["keywords"] if kw in text_lower)
        for name, data in CATEGORIES.items()
    }
    scores = {k: v for k, v in scores.items() if v > 0}

    if not scores:
        return {"name": "Geral", "color": "#6b7280"}

    best = max(scores, key=scores.get)
    return {
        "name": best,
        "color": CATEGORIES[best]["color"],
    }

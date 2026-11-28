"""Testes unitários e de contrato HTTP do serviço independente Venue Intelligence IA."""
from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

import main as ai_main

client = TestClient(ai_main.app)


def test_health_publico():
    r = client.get("/ai/v1/health")
    assert r.status_code == 200
    dados = r.json()
    assert dados["status"] == "ok"
    assert dados["servico"] == "venue-intelligence-ai"


def test_inferencia_e_segredo_x_ai_secret(monkeypatch):
    monkeypatch.setattr(
        ai_main,
        "ai_settings",
        SimpleNamespace(secret="segredo-ia-render", timeout_seg=2.5, cors_origins=("*",)),
    )

    sem_segredo = client.post(
        "/ai/v1/inferencia",
        json={"pdv_id": 1, "area_m2": 23.0, "tempo_servico_seg": 38.0, "postos_atendimento": 1, "pax_count": 6},
    )
    assert sem_segredo.status_code == 401

    headers = {"X-AI-Secret": "segredo-ia-render"}
    ok = client.post(
        "/ai/v1/inferencia",
        headers=headers,
        json={"pdv_id": 1, "area_m2": 23.0, "tempo_servico_seg": 38.0, "postos_atendimento": 1, "pax_count": 6},
    )
    assert ok.status_code == 200
    assert ok.json()["tempo_espera_seg"] == 228
    assert ok.json()["status_cor"] == "VERDE"

    down = client.post(
        "/ai/v1/inferencia",
        headers=headers,
        json={
            "pdv_id": 1,
            "area_m2": 23.0,
            "tempo_servico_seg": 38.0,
            "postos_atendimento": 1,
            "pax_count": 6,
            "simular_falha_ia": "DOWN_503",
        },
    )
    assert down.status_code == 503

    invalido = client.post(
        "/ai/v1/inferencia",
        headers=headers,
        json={"pdv_id": 1, "area_m2": 23.0, "tempo_servico_seg": 38.0, "pax_count": 6, "extra": True},
    )
    assert invalido.status_code == 400


def test_yolo_scan_e_predicoes_calcular():
    r_yolo = client.post(
        "/ai/v1/yolo-scan",
        json={"video_origem": "video_teste_04.mp4", "frame_indice": 3, "pessoas_fila_simuladas": 6, "pessoas_estande_simuladas": 8},
    )
    assert r_yolo.status_code == 200
    assert len(r_yolo.json()["coordenadas_fila"]) == 6
    assert len(r_yolo.json()["coordenadas_estande"]) == 8

    base_t = 1_700_000_000_000
    amostras = [{"timestamp_ms": base_t + i * 60_000, "espera_min": 2.0 + i * 0.5} for i in range(6)]
    r_pred = client.post(
        "/ai/v1/predicoes/calcular",
        json={
            "limite_espera_min": 8.0,
            "zonas": [{"zona_id": "zona-1", "nome": "Z1", "setor": "CATRACA", "amostras": amostras}],
        },
    )
    assert r_pred.status_code == 200
    prev = r_pred.json()["previsoes"][0]
    assert prev["suficiente"] is True
    assert prev["projecao_5m"] == 7.0
    assert prev["projecao_10m"] == 9.5
    assert prev["nivel_alerta"] == "AVISO"

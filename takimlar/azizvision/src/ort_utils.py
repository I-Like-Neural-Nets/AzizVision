"""ONNX Runtime oturumlarini TIDL C7x secimi ve guvenli geri donusle acar."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional


def oturum_ac(
    ort: Any,
    onnx_yolu: str,
    providers: List[str],
    provider_options: List[Dict[str, str]],
    tidl_index: Optional[int],
    logger: logging.Logger,
) -> Any:
    """Seçili TIDL çekirdeği açılamazsa çekirdek 1'e, sonra CPU'ya geri döner."""
    try:
        return ort.InferenceSession(onnx_yolu, providers=providers, provider_options=provider_options)
    except Exception as hata:
        if tidl_index is None or providers[tidl_index] != "TIDLExecutionProvider":
            raise

        options = [dict(secenek) for secenek in provider_options]
        cekirdek = options[tidl_index].get("core_number", "1")
        if str(cekirdek) != "1":
            logger.warning("TIDL C7x-%s oturumu acilamadi; cekirdek 1 yeniden denenecek (%s)", cekirdek, str(hata)[:120])
            options[tidl_index].pop("core_number", None)
            try:
                return ort.InferenceSession(onnx_yolu, providers=providers, provider_options=options)
            except Exception as tekrar_hata:
                hata = tekrar_hata

        logger.warning("TIDL oturumu acilamadi (%s); CPU'ya dusuluyor", str(hata)[:120])
        return ort.InferenceSession(onnx_yolu, providers=["CPUExecutionProvider"])

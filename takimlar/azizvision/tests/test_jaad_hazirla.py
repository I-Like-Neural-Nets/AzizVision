"""JAAD XML yaya yorungesi okuyucu birim testleri."""

from __future__ import annotations

import sys
from pathlib import Path

TRAINING_DIR = Path(__file__).resolve().parents[1] / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from jaad_hazirla import xml_izleri_oku


def test_xml_izleri_oku_temel(tmp_path: Path):
    xml_metin = """<annotations>
      <meta><task><original_size><width>1000</width><height>500</height></original_size></task></meta>
      <track label="pedestrian">
        <box frame="0" outside="0" xtl="100" ytl="100" xbr="200" ybr="300">
          <attribute name="id">p1</attribute>
          <attribute name="cross">not-crossing</attribute>
          <attribute name="action">walking</attribute>
          <attribute name="look">looking</attribute>
          <attribute name="occlusion">none</attribute>
        </box>
        <box frame="1" outside="0" xtl="110" ytl="100" xbr="210" ybr="300">
          <attribute name="id">p1</attribute>
          <attribute name="cross">crossing</attribute>
          <attribute name="action">walking</attribute>
          <attribute name="look">looking</attribute>
          <attribute name="occlusion">none</attribute>
        </box>
      </track>
    </annotations>"""
    yol = tmp_path / "video_0001.xml"
    yol.write_text(xml_metin, encoding="utf-8")

    satirlar, ist = xml_izleri_oku(yol, fps=30.0, min_kare=2)
    assert len(satirlar) == 2
    assert ist == {"iz": 1, "gecis_iz": 1}
    assert satirlar[0]["x_ayak"] == 0.15
    assert satirlar[0]["y_ayak"] == 0.6
    assert satirlar[0]["cross"] == 0
    assert satirlar[1]["cross"] == 1

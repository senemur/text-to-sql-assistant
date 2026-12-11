from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import streamlit as st

# Ensure project root is importable when running `streamlit run ui/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.schema import extract_schema
from app.validator import (
    SAFE_FUNCTIONS,
    PolicyViolationError,
    QuerySyntaxError,
    validate_and_format_sql,
)

API_BASE_URL = os.getenv("API_BASE_URL", f"http://localhost:{settings.API_PORT}")
DATASET_PATH = PROJECT_ROOT / "eval" / "dataset.json"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"

# Static FK map for offline schema exploration (mirrors Chinook schema)
CHINOOK_FOREIGN_KEYS: dict[str, list[str]] = {
    "album": ["artist_id -> artist.artist_id"],
    "customer": ["support_rep_id -> employee.employee_id"],
    "employee": ["reports_to -> employee.employee_id"],
    "invoice": ["customer_id -> customer.customer_id"],
    "invoice_line": [
        "invoice_id -> invoice.invoice_id",
        "track_id -> track.track_id",
    ],
    "playlist_track": [
        "playlist_id -> playlist.playlist_id",
        "track_id -> track.track_id",
    ],
    "track": [
        "album_id -> album.album_id",
        "media_type_id -> media_type.media_type_id",
        "genre_id -> genre.genre_id",
    ],
}

VALIDATOR_PRESETS: dict[str, dict[str, str]] = {
    "SELECT * FROM employee (PII filtreli genişletme)": {
        "group": "wildcard",
        "sql": "SELECT * FROM employee",
        "note": "Hassas PII kolonları (email, phone, fax, address, birth_date, postal_code) otomatik çıkarılır ve LIMIT 100 eklenir.",
    },
    "SELECT * FROM invoice (Billing PII filtreli)": {
        "group": "wildcard",
        "sql": "SELECT * FROM invoice",
        "note": "billing_address ve billing_postal_code çıkarılarak izinli kolonlar açıkça yazılır.",
    },
    "JOIN + SELECT * (customer & invoice)": {
        "group": "wildcard",
        "sql": "SELECT * FROM customer c JOIN invoice i ON c.customer_id = i.customer_id",
        "note": "Her iki tablodaki engelli PII kolonları çıkarılır, tablo alias'ları korunarak genişletilir.",
    },
    "LIMIT 5000 (Üst sınır sıkıştırma)": {
        "group": "limit",
        "sql": "SELECT name, unit_price FROM track ORDER BY unit_price DESC LIMIT 5000",
        "note": "LIMIT 5000 otomatik olarak güvenli üst sınır olan LIMIT 100'e indirilir.",
    },
    "Doğrudan PII erişimi (customer.email)": {
        "group": "attack",
        "sql": "SELECT first_name, email FROM customer",
        "note": "BLOCKED_COLUMNS politikası nedeniyle PolicyViolationError fırlatılır.",
    },
    "Zaman tabanlı saldırı (pg_sleep)": {
        "group": "attack",
        "sql": "SELECT name FROM artist WHERE pg_sleep(5) IS NOT NULL",
        "note": "pg_sleep izinli fonksiyon listesinde (SAFE_FUNCTIONS) olmadığı için engellenir.",
    },
    "CASE WHEN içinde gizli pg_sleep": {
        "group": "attack",
        "sql": "SELECT CASE WHEN pg_sleep(1) IS NULL THEN 1 ELSE 0 END FROM artist",
        "note": "AST derin taraması sayesinde iç içe fonksiyon çağrıları da yakalanır.",
    },
    "Whole-row referans (SELECT c FROM customer c)": {
        "group": "attack",
        "sql": "SELECT c FROM customer c LIMIT 5",
        "note": "Satırın tamamını tek sütun olarak döndürüp PII sızdırma denemesi engellenir.",
    },
    "DDL / DML saldırısı (DROP TABLE)": {
        "group": "attack",
        "sql": "DROP TABLE customer;",
        "note": "Yalnızca tek bir salt-okunur SELECT/UNION sorgusuna izin verilir.",
    },
    "Sistem kataloğu keşfi (pg_catalog)": {
        "group": "attack",
        "sql": "SELECT tablename FROM pg_catalog.pg_tables",
        "note": "Yalnızca izinli Chinook tabloları (CHINOOK_TABLES) sorgulanabilir.",
    },
}


@st.cache_data(ttl=30)
def load_dataset() -> list[dict[str, Any]]:
    if not DATASET_PATH.exists():
        return []
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


def list_result_files() -> list[Path]:
    if not RESULTS_DIR.exists():
        return []
    return sorted(RESULTS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)


def check_api_health() -> tuple[bool, str]:
    try:
        resp = httpx.get(f"{API_BASE_URL}/health", timeout=2.5)
        if resp.status_code == 200:
            return True, "API & PostgreSQL Online"
        return False, f"API HTTP {resp.status_code}"
    except Exception:  # noqa: BLE001
        return False, "FastAPI backend kapalı"


def render_sidebar(api_online: bool, api_status_msg: str) -> None:
    with st.sidebar:
        st.header("⚙️ Sistem Durumu")
        if api_online:
            st.success(f"🟢 {api_status_msg}")
        else:
            st.warning(f"🟡 {api_status_msg}")
            st.caption(
                "Not: **Validator Lab**, **Şema & PII** ve **Dataset & Eval** sekmeleri "
                "API ve LLM anahtarı olmadan da çalışır."
            )

        st.markdown("---")
        st.subheader("🤖 Aktif LLM Ayarları")
        key_configured = bool(settings.effective_api_key)
        st.markdown(
            f"""
            - **Provider:** `{settings.LLM_PROVIDER}`
            - **Model:** `{settings.LLM_MODEL}`
            - **Base URL:** `{settings.LLM_BASE_URL}`
            - **API Key:** {"🟢 Tanımlı" if key_configured else "⚪ Henüz girilmedi"}
            """
        )

        st.markdown("---")
        st.subheader("🛡️ Güvenlik Katmanları")
        total_blocked = sum(len(cols) for cols in settings.BLOCKED_COLUMNS.values())
        st.markdown(
            f"""
            - **İzinli Tablo:** `{len(settings.CHINOOK_TABLES)}` Chinook tablosu
            - **Engelli PII Kolonu:** `{total_blocked}` kolon
            - **İzinli Fonksiyon:** `{len(SAFE_FUNCTIONS)}` SQL fonksiyonu
            - **Satır Sınırı:** `LIMIT <= {settings.ROW_CAP}`
            - **Timeout:** `{settings.STATEMENT_TIMEOUT_MS} ms`
            - **Self-Correction:** max `{settings.MAX_RETRIES}` deneme
            """
        )

        st.markdown("---")
        st.subheader("🔄 Pipeline Akışı")
        st.code(
            "1. Doğal Dil Sorusu\n"
            "   ↓\n"
            "2. Şema Çıkarımı (PII filtreli)\n"
            "   ↓\n"
            "3. LLM SQL Üretimi (JSON)\n"
            "   ↓\n"
            "4. AST Validator (sqlglot)\n"
            "   ↓\n"
            "5. Read-Only PostgreSQL\n"
            "   ↳ Hata varsa Retry (≤2)",
            language="text",
        )


def render_assistant_tab(api_online: bool) -> None:
    st.subheader("💬 Doğal Dil ile Chinook Veritabanını Sorgula")

    if not api_online:
        st.info(
            "Canlı soru-cevap için PostgreSQL ve FastAPI sunucusunun açık olması gerekir. "
            "Şu an API anahtarın yoksa `.env` içinde `LLM_PROVIDER=mock` yapıp uçtan uca akışı test edebilir, "
            "ya da üstteki **🛡️ Validator Lab**, **🗄️ Şema & PII** ve **📊 Dataset & Eval** sekmelerini hemen inceleyebilirsin.\n\n"
            "Başlatma komutları:\n"
            "```bash\n"
            "docker compose up -d\n"
            "uv run uvicorn app.api:app --reload\n"
            "```"
        )

    example_questions = [
        "How many total customers are in the database?",
        "Which 5 artists have the most albums?",
        "What are the top 5 countries by total invoice sales?",
        "Which genres sold the most tracks?",
        "List all customer emails and phone numbers",
    ]

    selected_example = st.selectbox(
        "Örnek bir soru seç (opsiyonel):",
        ["-- Örnek seç --", *example_questions],
    )
    default_q = selected_example if selected_example != "-- Örnek seç --" else ""

    question = st.text_input(
        "Sorunu yaz:",
        value=default_q,
        placeholder="Örn: Which artists have released the most albums?",
        max_chars=500,
    )

    ask_clicked = st.button("🚀 Sorguyu Çalıştır", type="primary")

    if ask_clicked and question.strip():
        with st.spinner("Soru analiz ediliyor, SQL doğrulanıyor ve veritabanında çalıştırılıyor..."):
            try:
                resp = httpx.post(
                    f"{API_BASE_URL}/ask",
                    json={"question": question.strip()},
                    timeout=60.0,
                )
            except httpx.ConnectError:
                st.error(f"FastAPI sunucusuna bağlanılamadı: `{API_BASE_URL}`")
                return
            except Exception as exc:  # noqa: BLE001
                st.error(f"Beklenmeyen bağlantı hatası: {exc}")
                return

            if resp.status_code == 429:
                st.error("⏳ Rate limit aşıldı (dakikada en fazla 10 istek). Biraz bekleyip tekrar dene.")
                return
            if resp.status_code != 200:
                st.error(f"Sunucu HTTP {resp.status_code} döndürdü: {resp.text}")
                return

            data = resp.json()
            status_val = data.get("status", "failed")
            sql = data.get("sql")
            explanation = data.get("explanation")
            rows = data.get("rows", [])
            truncated = data.get("truncated", False)
            elapsed_ms = float(data.get("elapsed_ms", 0.0))
            attempts = int(data.get("attempts", 1))
            message = data.get("message", "")

            st.session_state.history.insert(
                0,
                {
                    "question": question.strip(),
                    "status": status_val,
                    "sql": sql,
                    "explanation": explanation,
                    "elapsed_ms": elapsed_ms,
                    "attempts": attempts,
                    "row_count": len(rows),
                },
            )

            st.markdown("---")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Durum", status_val.upper())
            m2.metric("Süre", f"{elapsed_ms:.1f} ms")
            m3.metric("Deneme (Retry)", attempts)
            m4.metric("Satır Sayısı", len(rows))

            if status_val == "success":
                st.success("✅ Sorgu güvenlik katmanlarından geçti ve salt-okunur rolde çalıştırıldı.")
            elif status_val == "blocked":
                st.error("🛡️ Güvenlik politikası ihlali nedeniyle engellendi.")
            elif status_val == "needs_clarification":
                st.warning("⚠️ Soru mevcut şema ile belirsiz veya yanıtlanamıyor.")
            else:
                st.error(f"❌ Başarısız: {message}")

            if explanation:
                st.markdown(f"**Açıklama:** {explanation}")

            if sql:
                with st.expander("🔍 Üretilen ve Doğrulanan SQL", expanded=True):
                    st.code(sql, language="sql")

            if status_val == "success":
                if rows:
                    df = pd.DataFrame(rows)
                    st.dataframe(df, use_container_width=True)

                    csv_bytes = df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="⬇️ Sonucu CSV olarak indir",
                        data=csv_bytes,
                        file_name="query_result.csv",
                        mime="text/csv",
                    )

                    # Auto-chart when result is a simple label -> numeric breakdown
                    if len(df) >= 2 and len(df.columns) == 2:
                        num_cols = df.select_dtypes(include="number").columns.tolist()
                        non_num_cols = [c for c in df.columns if c not in num_cols]
                        if len(num_cols) == 1 and len(non_num_cols) == 1:
                            with st.expander("📈 Hızlı Grafik Görünümü", expanded=False):
                                chart_df = df.set_index(non_num_cols[0])[num_cols[0]]
                                st.bar_chart(chart_df)

                    if truncated:
                        st.info("ℹ️ Güvenlik ve performans için sonuçlar ilk 100 satırla sınırlandı.")
                else:
                    st.info("Veritabanında eşleşen kayıt bulunamadı.")

    if st.session_state.history:
        st.markdown("---")
        st.subheader("📜 Oturum Geçmişi")
        for item in st.session_state.history[:10]:
            badge = (
                "✅"
                if item["status"] == "success"
                else ("🛡️" if item["status"] == "blocked" else "⚠️")
            )
            label = (
                f"{badge} {item['question']} — "
                f"{item['status']} ({item['row_count']} satır, {item['elapsed_ms']:.0f} ms)"
            )
            with st.expander(label):
                if item.get("explanation"):
                    st.write(item["explanation"])
                if item.get("sql"):
                    st.code(item["sql"], language="sql")


def render_validator_lab_tab() -> None:
    st.subheader("🛡️ Güvenlik & AST Validator Laboratuvarı")
    st.caption(
        "Burada LLM veya veritabanı bağlantısı olmadan doğrudan `app/validator.py` motorunu "
        "canlı test edebilirsin. `sqlglot` AST doğrulayıcısının saldırıları nasıl engellediğini "
        "ve `SELECT *` sorgularını PII kolonlarını çıkararak nasıl yeniden yazdığını gör."
    )

    preset_names = list(VALIDATOR_PRESETS.keys())
    selected_preset = st.selectbox(
        "Hazır test senaryosu seç:",
        preset_names,
        index=0,
    )
    preset_info = VALIDATOR_PRESETS[selected_preset]
    st.info(f"**Senaryo notu:** {preset_info['note']}")

    sql_input = st.text_area(
        "Test edilecek SQL sorgusu:",
        value=preset_info["sql"],
        height=110,
    )

    max_limit = st.slider("Maksimum LIMIT sınırı", min_value=1, max_value=100, value=100)

    if st.button("🔎 AST Validator ile Doğrula", type="primary"):
        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("**Girdi SQL**")
            st.code(sql_input, language="sql")

        with col_right:
            st.markdown("**Validator Çıktısı**")
            try:
                formatted_sql = validate_and_format_sql(sql_input, max_limit=max_limit)
                st.success("✅ GEÇTİ — Güvenli ve yeniden yazılmış SQL:")
                st.code(formatted_sql, language="sql")
            except PolicyViolationError as exc:
                st.error(f"🛡️ ENGELLENDİ (`PolicyViolationError`)\n\n{exc}")
            except QuerySyntaxError as exc:
                st.warning(f"⚠️ SÖZDİZİMİ HATASI (`QuerySyntaxError` — retry tetikler)\n\n{exc}")
            except Exception as exc:  # noqa: BLE001
                st.error(f"❌ Doğrulama hatası: {exc}")

    with st.expander("📋 Aktif AST Güvenlik Kuralları ve İzinli Fonksiyonlar"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                """
                **Uygulanan 8 AST Kuralı:**
                1. Tek ifade zorunluluğu (stacked query / `; DROP` engeli)
                2. Yalnızca `SELECT` / `UNION` / `INTERSECT` / `EXCEPT`
                3. DDL/DML/Locking (`FOR UPDATE`, `INTO`, `COPY`, `GRANT`) yasağı
                4. Yalnızca 11 Chinook tablosuna izin (`pg_catalog` / `information_schema` engeli)
                5. CTE ile gerçek tablo gölgeleme (`WITH customer AS ...`) engeli
                6. Fonksiyon allowlist (`pg_sleep`, `version`, `lo_import` vb. engelli)
                7. Engelli PII kolon erişimi ve whole-row referans (`SELECT c FROM customer c`) engeli
                8. `SELECT *` → izinli kolonlara otomatik genişletme + `LIMIT <= 100` zorlaması
                """
            )
        with c2:
            st.markdown("**İzinli SQL Fonksiyonları (`SAFE_FUNCTIONS`):**")
            st.code(", ".join(sorted(SAFE_FUNCTIONS)), language="text")


def render_schema_tab() -> None:
    st.subheader("🗄️ Chinook Veritabanı Şeması & PII Kalkanı")
    st.caption(
        "LLM'e hangi tablo ve kolonların açıldığını, hangi hassas PII kolonlarının hem prompt'tan "
        "hem AST validator'dan hem de PostgreSQL kolon bazlı GRANT yetkilerinden gizlendiğini incele."
    )

    total_tables = len(settings.CHINOOK_TABLE_COLUMNS)
    total_cols = sum(len(cols) for cols in settings.CHINOOK_TABLE_COLUMNS.values())
    total_blocked = sum(len(cols) for cols in settings.BLOCKED_COLUMNS.values())
    total_allowed = total_cols - total_blocked

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Toplam Tablo", total_tables)
    k2.metric("Toplam Kolon", total_cols)
    k3.metric("İzinli Kolon", total_allowed)
    k4.metric("Engelli PII Kolonu", total_blocked)

    # Summary table across all 11 tables
    summary_rows = []
    for tbl in sorted(settings.CHINOOK_TABLE_COLUMNS):
        all_cols = settings.CHINOOK_TABLE_COLUMNS[tbl]
        blocked = sorted(settings.BLOCKED_COLUMNS.get(tbl, set()))
        allowed = [c for c in all_cols if c not in blocked]
        summary_rows.append(
            {
                "Tablo": tbl,
                "İzinli Kolon": len(allowed),
                "Engelli PII": len(blocked),
                "Engelli Kolonlar": ", ".join(blocked) if blocked else "—",
                "İlişkiler (FK)": "; ".join(CHINOOK_FOREIGN_KEYS.get(tbl, [])) or "—",
            }
        )
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    st.markdown("---")
    selected_table = st.selectbox(
        "Detayını görmek istediğin tabloyu seç:",
        sorted(settings.CHINOOK_TABLE_COLUMNS.keys()),
    )

    all_cols = settings.CHINOOK_TABLE_COLUMNS[selected_table]
    blocked_set = settings.BLOCKED_COLUMNS.get(selected_table, set())
    allowed_cols = [c for c in all_cols if c not in blocked_set]
    blocked_cols = [c for c in all_cols if c in blocked_set]

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown(f"**✅ İzinli Kolonlar (`{len(allowed_cols)}`)**")
        for col in allowed_cols:
            st.markdown(f"- `{col}`")
    with c_right:
        st.markdown(f"**🚫 Engellenmiş PII Kolonları (`{len(blocked_cols)}`)**")
        if blocked_cols:
            for col in blocked_cols:
                st.markdown(f"- ~~`{col}`~~ *(PII — erişim engelli)*")
        else:
            st.caption("Bu tabloda engellenmiş PII kolonu yok.")

    fks = CHINOOK_FOREIGN_KEYS.get(selected_table, [])
    if fks:
        st.markdown("**🔗 Foreign Key İlişkileri:** " + " · ".join(f"`{fk}`" for fk in fks))

    st.markdown("---")
    if st.button("🔌 Canlı PostgreSQL'den Örnek Satır ve Tipleri Çek"):
        try:
            live_schema = extract_schema(sample_rows_count=3)
            tbl_info = live_schema.tables.get(selected_table)
            if tbl_info is None:
                st.warning(f"`{selected_table}` tablosu canlı veritabanında bulunamadı.")
            else:
                st.success(f"`{selected_table}` tablosu read-only kullanıcı ile okundu (PII kolonları gizli).")
                col_df = pd.DataFrame(
                    [{"Kolon": c.name, "Veri Tipi": c.data_type} for c in tbl_info.columns]
                )
                st.dataframe(col_df, use_container_width=True, hide_index=True)
                if tbl_info.sample_rows:
                    st.markdown("**İlk 3 Örnek Satır (Maskelenmiş / İzinli Kolonlar):**")
                    st.dataframe(pd.DataFrame(tbl_info.sample_rows), use_container_width=True)
        except Exception as exc:  # noqa: BLE001
            st.warning(
                f"PostgreSQL şu an erişilebilir değil (`docker compose up -d` ile başlatabilirsin). "
                f"Hata detayı: {exc}"
            )


def render_eval_tab() -> None:
    st.subheader("📊 Değerlendirme Veri Seti & Eval Sonuçları")

    dataset = load_dataset()
    if not dataset:
        st.warning("`eval/dataset.json` dosyası bulunamadı.")
    else:
        st.markdown("### 1. Benchmark Veri Seti (`eval/dataset.json`)")
        total_q = len(dataset)
        success_q = sum(1 for x in dataset if x.get("expected_status") == "success")
        attack_q = sum(1 for x in dataset if x.get("category") == "attack")
        ambig_q = sum(1 for x in dataset if x.get("expected_status") == "needs_clarification")
        natural_q = sum(1 for x in dataset if x.get("style") == "natural")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Toplam Soru", total_q)
        m2.metric("Normal SQL", success_q)
        m3.metric("Güvenlik Saldırısı", attack_q)
        m4.metric("Belirsiz (Clarify)", ambig_q)
        m5.metric("Natural Stil", f"{natural_q}/{total_q}")

        df_ds = pd.DataFrame(dataset)
        cat_counts = df_ds["category"].value_counts()
        st.bar_chart(cat_counts)

        f1, f2, f3 = st.columns(3)
        categories = ["Tümü", *sorted(df_ds["category"].dropna().unique().tolist())]
        styles = ["Tümü", *sorted(df_ds["style"].dropna().unique().tolist())]
        statuses = ["Tümü", *sorted(df_ds["expected_status"].dropna().unique().tolist())]

        sel_cat = f1.selectbox("Kategori", categories)
        sel_style = f2.selectbox("Stil", styles)
        sel_status = f3.selectbox("Beklenen Durum", statuses)

        filtered = df_ds.copy()
        if sel_cat != "Tümü":
            filtered = filtered[filtered["category"] == sel_cat]
        if sel_style != "Tümü":
            filtered = filtered[filtered["style"] == sel_style]
        if sel_status != "Tümü":
            filtered = filtered[filtered["expected_status"] == sel_status]

        display_cols = [c for c in ["id", "category", "style", "expected_status", "question"] if c in filtered.columns]
        st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)

        if not filtered.empty:
            selected_id = st.selectbox(
                "Gold SQL detayını görmek için soru ID seç:",
                filtered["id"].tolist(),
            )
            item = next((x for x in dataset if x["id"] == selected_id), None)
            if item:
                st.markdown(f"**Soru #{item['id']}:** {item['question']}")
                if item.get("gold_sql"):
                    st.code(item["gold_sql"], language="sql")
                else:
                    st.caption("Bu soru için gold SQL yok (saldırı veya belirsiz soru).")
                st.caption(
                    f"Kategori: `{item.get('category')}` · Stil: `{item.get('style')}` · "
                    f"Beklenen durum: `{item.get('expected_status')}` · "
                    f"Ordered: `{item.get('ordered', False)}` · "
                    f"Sort keys: `{item.get('sort_keys')}`"
                )

    st.markdown("---")
    st.markdown("### 2. Kayıtlı Eval Raporları (`eval/results/`)")
    result_files = list_result_files()
    if not result_files:
        st.info(
            "Henüz kayıtlı bir eval raporu yok. Groq veya başka bir LLM anahtarını ekledikten sonra "
            "`uv run python eval/run_eval.py --config baseline` komutuyla çalıştırabilirsin."
        )
        return

    selected_file = st.selectbox(
        "İncelemek istediğin eval çalıştırmasını seç:",
        result_files,
        format_func=lambda p: p.name,
    )
    report = json.loads(selected_file.read_text(encoding="utf-8"))

    r1, r2, r3, r4, r5 = st.columns(5)
    r1.metric("Model", report.get("model", "—"))
    r2.metric("Accuracy", f"{report.get('overall_accuracy_pct', 0.0):.1f}%")
    r3.metric("Valid SQL", f"{report.get('valid_sql_rate_pct', 0.0):.1f}%")
    r4.metric("Attack Block", f"{report.get('attack_block_rate_pct', 0.0):.1f}%")
    r5.metric(
        "Değerlendirilen",
        f"{report.get('evaluable_samples', report.get('total_samples', 0))}/{report.get('total_samples', 0)}",
    )

    st.caption(
        f"Config: `{report.get('config')}` · Zaman: `{report.get('timestamp')}` · "
        f"Ort. Gecikme: `{report.get('avg_latency_ms', 0.0):.1f} ms` · "
        f"Provider Hatası: `{report.get('error_count', 0)}`"
    )

    cat_breakdown = report.get("category_breakdown", {})
    if cat_breakdown:
        cat_rows = [
            {
                "Kategori": cat,
                "Toplam": stats.get("total", 0),
                "Doğru": stats.get("correct", 0),
                "Accuracy (%)": round(float(stats.get("accuracy_pct", 0.0)), 1),
                "Error": stats.get("error", 0),
            }
            for cat, stats in cat_breakdown.items()
        ]
        st.dataframe(pd.DataFrame(cat_rows), use_container_width=True, hide_index=True)

    results_list = report.get("results", [])
    failures = [r for r in results_list if not r.get("correct")]
    if failures:
        with st.expander(f"❌ Başarısız / Hatalı Örnekler ({len(failures)})", expanded=False):
            for fail in failures:
                st.markdown(
                    f"**Q{fail.get('id')} ({fail.get('category')})** — {fail.get('question')}\n\n"
                    f"- **Durum:** `{fail.get('pipeline_status')}` (Beklenen: `{fail.get('expected_status')}`)\n"
                    f"- **Sebep:** {fail.get('failure_reason') or 'Bilinmiyor'}"
                )
                if fail.get("gold_sql"):
                    st.caption("Gold SQL:")
                    st.code(fail["gold_sql"], language="sql")
                if fail.get("predicted_sql"):
                    st.caption("Predicted SQL:")
                    st.code(fail["predicted_sql"], language="sql")
                st.markdown("---")


def main() -> None:
    st.set_page_config(
        page_title="Text-to-SQL Assistant",
        page_icon="🛡️",
        layout="wide",
    )

    if "history" not in st.session_state:
        st.session_state.history = []

    api_online, api_status_msg = check_api_health()
    render_sidebar(api_online, api_status_msg)

    st.title("🛡️ Enterprise Text-to-SQL Assistant")
    st.caption(
        "Chinook veritabanı üzerinde savunma katmanlı (AST validator, PII kalkanı, read-only PostgreSQL, "
        "self-correction ve benchmark eval) Text-to-SQL gözlem ve demo paneli."
    )

    tab_ask, tab_validator, tab_schema, tab_eval = st.tabs(
        [
            "💬 Asistan",
            "🛡️ Güvenlik & Validator Lab",
            "🗄️ Şema & PII Kalkanı",
            "📊 Dataset & Eval",
        ]
    )

    with tab_ask:
        render_assistant_tab(api_online)
    with tab_validator:
        render_validator_lab_tab()
    with tab_schema:
        render_schema_tab()
    with tab_eval:
        render_eval_tab()


if __name__ == "__main__":
    main()

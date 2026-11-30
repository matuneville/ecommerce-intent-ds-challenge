"""Generador reproducible de una base de datos sintética (DuckDB) para el Ejercicio 1 (SQL).

Crea las tablas definidas en el DER (`Persona`, `Tarjeta`, `Compra`) más una tabla
particionada por fecha de foto (`Persona_Hist`) para validar el punto EXTRA de `sql-2`.

Incluye:
- Casos borde determinísticos para validar `sql-1` y `sql-2`.
- Volumen histórico sintético en `Compra` (10 años) para ilustrar el impacto de la
  optimización de rangos de fechas.

Uso:
    python src/generate_mock_db.py
    python src/generate_mock_db.py --db-path data/mock_bank.duckdb --historical-rows 50000
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


def _shift_month_start(ref_date: date, months_back: int) -> date:
    """Devuelve el primer día del mes desplazado `months_back` meses hacia atrás."""
    year = ref_date.year
    month = ref_date.month - months_back
    while month <= 0:
        month += 12
        year -= 1
    return date(year, month, 1)


def build_personas() -> pd.DataFrame:
    """Construye la tabla Persona con casos de árbol familiar de 3 generaciones."""
    rows = [
        # Generación 1: Abuelos (P3)
        (101, "Roberto Gómez", "10111222", date(1945, 3, 12), None, "MASCULINO"),
        (102, "Marta Silva", "10222333", date(1948, 7, 25), None, "FEMENINO"),
        # Generación 2: Progenitores (P2)
        (201, "Carlos Gómez", "20111222", date(1970, 5, 10), 101, "MASCULINO"),  # hijo de Roberto (M)
        (202, "Laura Silva", "20222333", date(1972, 9, 14), 102, "FEMENINO"),    # hija de Marta (F)
        (203, "Sofía Gómez", "20333444", date(1975, 1, 20), 101, "FEMENINO"),    # hija de Roberto (M)
        # Generación 3: Titulares / Nietos (P1) usados en sql-1 y sql-2
        (1, "Ana Gómez", "35111001", date(1995, 4, 15), 201, "FEMENINO"),        # abuelo: Roberto (M) -> entra en sql-2
        (2, "Bruno Silva", "35111002", date(1996, 8, 22), 202, "MASCULINO"),     # abuela: Marta (F) -> no entra en sql-2
        (3, "Carla Gómez", "35111003", date(1997, 2, 11), 203, "FEMENINO"),      # abuelo: Roberto (M) -> entra en sql-2
        (4, "Diego Pérez", "35111004", date(1990, 11, 3), None, "MASCULINO"),    # sin padre cargado -> no entra en sql-2
        (5, "Elena Ruiz", "35111005", date(1992, 6, 30), 201, "FEMENINO"),       # abuelo: Roberto (M) -> entra en sql-2
        (6, "Facundo Díaz", "35111006", date(1994, 12, 5), None, "MASCULINO"),   # sin padre cargado -> no entra en sql-2
    ]
    return pd.DataFrame(
        rows,
        columns=["id", "nombre", "dni", "fecha_nacimiento", "id_padre", "sexo"],
    )


def build_tarjetas(ref_date: date) -> pd.DataFrame:
    """Construye la tabla Tarjeta con titulares de 1 y 2 tarjetas."""
    vto_futuro = date(ref_date.year + 3, 12, 31)
    rows = [
        # Persona 1 (Ana): 2 tarjetas
        ("4000-0001-0001", 1, vto_futuro),
        ("4000-0001-0002", 1, vto_futuro),
        # Persona 2 (Bruno): 1 tarjeta (caso borde $5000 exactos)
        ("4000-0002-0001", 2, vto_futuro),
        # Persona 3 (Carla): 1 tarjeta ($4999 en FARMACIA + $15000 en INDUMENTARIA)
        ("4000-0003-0001", 3, vto_futuro),
        # Persona 4 (Diego): 1 tarjeta (gasto de $8000 hace 3 meses)
        ("4000-0004-0001", 4, vto_futuro),
        # Persona 5 (Elena): 1 tarjeta (gastó $6000 en M-2 pero también gastó en M-1)
        ("4000-0005-0001", 5, vto_futuro),
        # Persona 6 (Facundo): 2 tarjetas (gastó $5200 en A en M-2; B nunca usada)
        ("4000-0006-0001", 6, vto_futuro),
        ("4000-0006-0002", 6, vto_futuro),
        # Tarjeta histórica para volumen de ruido (perteneciente a persona 101)
        ("4000-0101-0001", 101, vto_futuro),
    ]
    return pd.DataFrame(rows, columns=["nro_tarjeta", "id_titular", "Fecha_vencimiento"])


def build_compras(ref_date: date, historical_rows: int = 50_000, seed: int = 42) -> pd.DataFrame:
    """Construye la tabla Compra con casos de prueba exactos + histórico de 10 años.

    Convención de ventanas (meses calendario cerrados):
    - último mes   (M-1): [inicio_ultimo_mes, fin_ultimo_mes)
    - mes anterior (M-2): [inicio_mes_anterior, inicio_ultimo_mes)
    """
    m1_start = _shift_month_start(ref_date, 1)  # inicio último mes
    m2_start = _shift_month_start(ref_date, 2)  # inicio mes anterior
    m3_start = _shift_month_start(ref_date, 3)  # hace 3 meses (fuera de ventana)

    deterministic_rows = [
        # --- Persona 1 (Ana): CALIFICA ($3000 + $2500 = $5500 en M-2) ---
        # En M-1 usa solo tarjeta 1 -> DEBE DEVOLVER 4000-0001-0002
        ("4000-0001-0001", "FARMACIA", m2_start + timedelta(days=4), 3000.0),
        ("4000-0001-0002", "SUPERMERCADOS", m2_start + timedelta(days=12), 2500.0),
        ("4000-0001-0001", "INDUMENTARIA", m1_start + timedelta(days=6), 1200.0),

        # --- Persona 2 (Bruno): CALIFICA (borde exacto $5000 en M-2, sin consumo en M-1) ---
        # DEBE DEVOLVER 4000-0002-0001
        ("4000-0002-0001", "SUPERMERCADOS", m2_start + timedelta(days=9), 5000.0),

        # --- Persona 3 (Carla): NO CALIFICA ($4999 en rubros válidos + $15000 en otro rubro) ---
        ("4000-0003-0001", "FARMACIA", m2_start + timedelta(days=3), 4999.0),
        ("4000-0003-0001", "INDUMENTARIA", m2_start + timedelta(days=15), 15000.0),

        # --- Persona 4 (Diego): NO CALIFICA ($8000 en M-3, fuera de ventana) ---
        ("4000-0004-0001", "SUPERMERCADOS", m3_start + timedelta(days=10), 8000.0),

        # --- Persona 5 (Elena): NO CALIFICA ($6000 en M-2, pero tuvo consumo en M-1) ---
        ("4000-0005-0001", "FARMACIA", m2_start + timedelta(days=7), 6000.0),
        ("4000-0005-0001", "GASTRONOMIA", m1_start + timedelta(days=2), 500.0),

        # --- Persona 6 (Facundo): CALIFICA ($5200 en M-2 con tarjeta 1; tarjeta 2 sin uso en M-1) ---
        # DEBE DEVOLVER 4000-0006-0002
        ("4000-0006-0001", "SUPERMERCADOS", m2_start + timedelta(days=18), 5200.0),
        ("4000-0006-0001", "FARMACIA", m1_start + timedelta(days=11), 100.0),
    ]
    df_cases = pd.DataFrame(
        deterministic_rows,
        columns=["nro_tarjeta", "rubro", "fecha_compra", "monto"],
    )

    if historical_rows <= 0:
        return df_cases

    # Volumen histórico sintético (entre hace 10 años y hace 4 meses) sobre tarjeta 101
    # para no interferir con los casos borde de M-2 y M-1.
    rng = np.random.default_rng(seed)
    hist_end = m3_start - timedelta(days=1)
    hist_start = date(ref_date.year - 10, 1, 1)
    total_days = (hist_end - hist_start).days

    random_offsets = rng.integers(0, total_days, size=historical_rows)
    hist_dates = [hist_start + timedelta(days=int(d)) for d in random_offsets]
    rubros = rng.choice(
        ["FARMACIA", "SUPERMERCADOS", "INDUMENTARIA", "GASTRONOMIA", "COMBUSTIBLE", "ELECTRONICA"],
        size=historical_rows,
    )
    montos = np.round(rng.uniform(100.0, 25000.0, size=historical_rows), 2)

    df_hist = pd.DataFrame(
        {
            "nro_tarjeta": "4000-0101-0001",
            "rubro": rubros,
            "fecha_compra": hist_dates,
            "monto": montos,
        }
    )

    return pd.concat([df_cases, df_hist], ignore_index=True)


def build_persona_hist(df_persona: pd.DataFrame, ref_date: date, n_days: int = 5) -> pd.DataFrame:
    """Genera fotos diarias históricas de Persona con la columna `partition_date`."""
    snapshots = []
    for offset in range(n_days - 1, -1, -1):
        snap = df_persona.copy()
        snap.insert(0, "partition_date", ref_date - timedelta(days=offset))
        snapshots.append(snap)
    return pd.concat(snapshots, ignore_index=True)


def generate_mock_db(
    db_path: Path,
    ref_date: date | None = None,
    historical_rows: int = 50_000,
) -> Path:
    """Crea la base de datos DuckDB con todas las tablas del Ejercicio 1."""
    ref_date = ref_date or date.today()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    df_persona = build_personas()
    df_tarjeta = build_tarjetas(ref_date)
    df_compra = build_compras(ref_date, historical_rows=historical_rows)
    df_persona_hist = build_persona_hist(df_persona, ref_date=ref_date, n_days=5)

    con = duckdb.connect(str(db_path))
    try:
        con.execute("""
            CREATE TABLE Persona (
                id INTEGER PRIMARY KEY,
                nombre VARCHAR NOT NULL,
                dni VARCHAR NOT NULL,
                fecha_nacimiento DATE,
                id_padre INTEGER,
                sexo VARCHAR
            );
        """)
        con.execute("INSERT INTO Persona SELECT * FROM df_persona;")

        con.execute("""
            CREATE TABLE Tarjeta (
                nro_tarjeta VARCHAR PRIMARY KEY,
                id_titular INTEGER NOT NULL,
                Fecha_vencimiento DATE
            );
        """)
        con.execute("INSERT INTO Tarjeta SELECT * FROM df_tarjeta;")

        con.execute("""
            CREATE TABLE Compra (
                nro_tarjeta VARCHAR NOT NULL,
                rubro VARCHAR NOT NULL,
                fecha_compra DATE NOT NULL,
                monto DOUBLE NOT NULL
            );
        """)
        con.execute("INSERT INTO Compra SELECT * FROM df_compra;")

        con.execute("""
            CREATE TABLE Persona_Hist (
                partition_date DATE NOT NULL,
                id INTEGER NOT NULL,
                nombre VARCHAR NOT NULL,
                dni VARCHAR NOT NULL,
                fecha_nacimiento DATE,
                id_padre INTEGER,
                sexo VARCHAR
            );
        """)
        con.execute("INSERT INTO Persona_Hist SELECT * FROM df_persona_hist;")
    finally:
        con.close()

    return db_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Genera la base DuckDB sintética para el Ejercicio 1.")
    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path("data/mock_bank.duckdb"),
        help="Ruta de salida del archivo DuckDB (default: data/mock_bank.duckdb).",
    )
    parser.add_argument(
        "--ref-date",
        type=date.fromisoformat,
        default=None,
        help="Fecha de referencia YYYY-MM-DD (default: fecha actual).",
    )
    parser.add_argument(
        "--historical-rows",
        type=int,
        default=50_000,
        help="Cantidad de compras históricas de relleno (default: 50000).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output_path = generate_mock_db(
        db_path=args.db_path,
        ref_date=args.ref_date,
        historical_rows=args.historical_rows,
    )
    print(f"Base sintética creada exitosamente en: {output_path.resolve()}")

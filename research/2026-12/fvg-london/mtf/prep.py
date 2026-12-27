"""M1 bars -> EURUSD/GBPUSD/XAUUSD .bin files for the multi-timeframe C tests."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "common"))
import m1_bars

for sym in ("EURUSD", "GBPUSD", "XAUUSD"):
    m1_bars.write(sym, *m1_bars.load(sym))

"""Deterministic dataset generator for Used Car Price Prediction using Stacking Regressor."""

from pathlib import Path
import numpy as np
import pandas as pd


MAKE_BASE = {
    "Maruti": 7.4,
    "Tata": 8.9,
    "Hyundai": 9.9,
    "Honda": 11.4,
    "Mahindra": 13.8,
    "Toyota": 16.8,
    "Volkswagen": 12.6,
    "BMW": 43.0,
    "Mercedes": 49.0,
}


def generate_stacking_car_data(n_samples: int = 3000, seed: int = 107) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    makes = list(MAKE_BASE.keys())
    make = rng.choice(makes, size=n_samples, p=[0.20, 0.14, 0.17, 0.11, 0.10, 0.09, 0.08, 0.06, 0.05])
    body_type = rng.choice(["Hatchback", "Sedan", "SUV", "Luxury"], size=n_samples, p=[0.30, 0.28, 0.32, 0.10])
    age_years = rng.integers(1, 16, size=n_samples)
    mileage_km = (age_years * rng.normal(11000, 3500, n_samples).clip(3000, 25000)).round().astype(int)
    fuel_type = rng.choice(["Petrol", "Diesel", "Hybrid", "Electric", "CNG"], size=n_samples, p=[0.45, 0.35, 0.07, 0.06, 0.07])
    transmission = np.where(np.isin(make, ["BMW", "Mercedes"]), "Automatic", rng.choice(["Manual", "Automatic"], size=n_samples, p=[0.64, 0.36]))
    owner_count = np.where(age_years <= 3, 1, rng.choice([1, 2, 3], size=n_samples, p=[0.48, 0.38, 0.14]))
    service_records = np.clip(age_years - rng.integers(0, 3, size=n_samples), 0, 15)
    accident_free = rng.choice([1, 0], size=n_samples, p=[0.88, 0.12])

    engine_cc = np.where(
        fuel_type == "Electric",
        0,
        (1080 + (body_type == "Sedan") * 380 + (body_type == "SUV") * 820 + (body_type == "Luxury") * 1200 + rng.normal(0, 130, n_samples))
        .clip(800, 3600)
        .round(-1)
        .astype(int),
    )
    horsepower = np.round(
        np.where(fuel_type == "Electric", 150 + (body_type == "Luxury") * 110, engine_cc * 0.075)
        + np.isin(make, ["BMW", "Mercedes"]) * 40
        + rng.normal(0, 8.5, n_samples),
        1,
    ).clip(58.0, 390.0)

    base = np.array([MAKE_BASE[m] for m in make])
    body_mult = np.where(body_type == "Hatchback", 0.85, np.where(body_type == "Sedan", 1.12, np.where(body_type == "SUV", 1.34, 1.55)))
    fuel_mult = np.where(fuel_type == "Electric", 1.22, np.where(fuel_type == "Hybrid", 1.16, np.where(fuel_type == "Diesel", 1.07, 1.0)))
    trans_mult = np.where(transmission == "Automatic", 1.13, 1.0)
    owner_mult = np.where(owner_count == 1, 1.0, np.where(owner_count == 2, 0.86, 0.73))
    cond_mult = np.where(accident_free == 1, 1.04, 0.82) * (1.0 + 0.004 * service_records)

    depr = np.exp(-0.105 * age_years) * np.exp(-0.0000027 * mileage_km)
    resale = base * body_mult * fuel_mult * trans_mult * owner_mult * cond_mult * depr
    resale = np.round((resale * rng.normal(1.0, 0.048, n_samples)).clip(1.3, 90.0), 2)

    return pd.DataFrame(
        {
            "make": make,
            "body_type": body_type,
            "age_years": age_years,
            "mileage_km": mileage_km,
            "fuel_type": fuel_type,
            "transmission": transmission,
            "owner_count": owner_count,
            "service_records": service_records,
            "accident_free": accident_free,
            "engine_cc": engine_cc,
            "horsepower": horsepower,
            "resale_price_lakhs": resale,
        }
    )


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "used_car_market_stacking.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_stacking_car_data()
    df.to_csv(out_path, index=False)
    print(f"Saved dataset with shape {df.shape} to {out_path}")


if __name__ == "__main__":
    main()

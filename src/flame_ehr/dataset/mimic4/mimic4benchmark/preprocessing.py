import json
import re
from warnings import simplefilter

import numpy as np
import pandas as pd
from pandas import DataFrame

from flame_ehr.dataset.mimic4.mimic4benchmark.util import dataframe_from_csv

simplefilter(action="ignore", category=pd.errors.PerformanceWarning)


###############################
# Non-time series preprocessing
###############################

g_map = {"F": 1, "M": 2, "OTHER": -1, "": 0}


def transform_gender(gender_series):
    global g_map
    return {
        "Gender": gender_series.fillna("").apply(
            lambda s: g_map[s] if s in g_map else g_map["OTHER"]
        )
    }


e_map = {
    "ASIAN": 1,
    "BLACK": 2,
    "CARIBBEAN ISLAND": 2,
    "HISPANIC": 3,
    "SOUTH AMERICAN": 3,
    "WHITE": 4,
    "MIDDLE EASTERN": 4,
    "PORTUGUESE": 4,
    "AMERICAN INDIAN": 5,
    "NATIVE HAWAIIAN": 5,
    "MULTIPLE RACE": 5,
    "MULTI RACE ETHNICITY": 5,
    "UNABLE TO OBTAIN": 0,
    "PATIENT DECLINED TO ANSWER": 0,
    "UNKNOWN": 0,
    "": 0,
    "OTHER": -1,
}


def transform_ethnicity(ethnicity_series):
    global e_map

    def aggregate_ethnicity(ethnicity_str):
        return ethnicity_str.replace(" OR ", "/").split(" - ")[0].split("/")[0]

    ethnicity_series = ethnicity_series.apply(aggregate_ethnicity)
    return {
        "Ethnicity": ethnicity_series.fillna("").apply(
            lambda s: e_map[s] if s in e_map else e_map["OTHER"]
        )
    }


i_map = {
    "Medicare": 1,
    "Medicaid": 2,
    "Government": 3,
    "Self Pay": 4,
    "Private": 5,
    "": 0,
    "Other": -1,
}


def trabsferm_insurance(insurance_series):
    global i_map
    return {
        "Insurance": insurance_series.fillna("").apply(
            lambda s: i_map[s] if s in i_map else i_map["OTHER"]
        )
    }


m_map = {
    "MARRIED": 1,
    "SINGLE": 2,
    "WIDOWED": 3,
    "DIVORCED": 4,
    "SEPARATED": 5,
    "LIFE PARTNER": 6,
    "UNKNOWN (DEFAULT)": 0,
    "": 0,
    "OTHER": -1,
}


def transform_marital_status(marital_status_series):
    global m_map
    return {
        "Marital_Status": marital_status_series.fillna("").apply(
            lambda s: m_map[s] if s in m_map else m_map["OTHER"]
        )
    }


def assemble_episodic_data(stays):
    data = {
        "Icustay": stays.stay_id,
        "Length of Stay": stays.los,
        "Mortality": stays.mortality,
        "Age": stays.age,
    }
    data.update(transform_gender(stays.gender))
    data.update(transform_ethnicity(stays.race))
    data.update(trabsferm_insurance(stays.insurance))
    data.update(transform_marital_status(stays.marital_status))
    data = DataFrame(data).set_index("Icustay")
    data = data[
        [
            "Ethnicity",
            "Gender",
            "Age",
            "Insurance",
            "Marital_Status",
            "Length of Stay",
            "Mortality",
        ]
    ]
    return data


###################################
# Time series preprocessing
###################################


def read_itemid_to_variable_map(fn, pr_fn, variable_column="level2"):
    var_map = dataframe_from_csv(fn, index_col=None).fillna("").astype(str)
    var_map.columns = var_map.columns.str.lower()
    with open(pr_fn) as f:
        cli_pres_map = json.load(f)
    var_map["predictor"] = ""
    for category in cli_pres_map.values():
        for predictor_name, predictor in category.items():
            if predictor["LEVEL2"] != "NOT-FOUND":
                var_map.loc[var_map["level2"] == predictor["LEVEL2"], "predictor"] = (
                    predictor_name
                )
                continue
            if predictor["LEVEL1"] != "NOT-FOUND":
                var_map.loc[var_map["level1"] == predictor["LEVEL1"], "predictor"] = (
                    predictor_name
                )
                continue
            var_map.loc[
                var_map["mimic label"].isin(predictor["MIMIC LABEL"]), "predictor"
            ] = predictor_name
    var_map = var_map[var_map["predictor"] != ""]
    var_map["count"] = var_map["count"].apply(lambda x: round(float(x)) if x else 0)
    var_map_ex = var_map[
        (var_map.predictor == "Arterial Base Excess")
        | (var_map.predictor == "Phosphorus")
    ]
    var_map = var_map[(var_map.status == "ready") & (var_map["count"] > 0)]
    var_map = pd.concat([var_map, var_map_ex], ignore_index=True)
    var_map.itemid = var_map.itemid.astype(int)
    var_map = var_map[
        [variable_column, "itemid", "mimic label", "predictor"]
    ].set_index("itemid")
    return var_map.rename(
        {variable_column: "variable", "mimic label": "mimic_label"}, axis=1
    )


def map_itemids_to_variables(events, var_map):
    return events.merge(var_map, left_on="itemid", right_index=True)


# SBP: some are strings of type SBP/DBP
def clean_sbp(df):
    v = df.value.astype(str).copy()
    idx = v.apply(lambda s: "/" in s)
    v.loc[idx] = v[idx].apply(lambda s: re.match(r"^(\d+)/(\d+)$", s).group(1))
    return v.astype(float)


def clean_dbp(df):
    v = df.value.astype(str).copy()
    idx = v.apply(lambda s: "/" in s)
    v.loc[idx] = v[idx].apply(lambda s: re.match(r"^(\d+)/(\d+)$", s).group(2))
    return v.astype(float)


# GLUCOSE, PH: sometimes have ERROR as value
def clean_lab(df):
    v = df.value.copy()
    idx = v.apply(
        lambda s: type(s) is str and not re.match(r"^(\d+(\.\d*)?|\.\d+)$", s)
    )
    v.loc[idx] = np.nan
    return v.astype(float)


# O2SAT: small number of 0<x<=1 that should be mapped to 0-100 scale
def clean_o2sat(df):
    # change "ERROR" to NaN
    v = df.value.copy()
    idx = v.apply(
        lambda s: type(s) is str and not re.match(r"^(\d+(\.\d*)?|\.\d+)$", s)
    )
    v.loc[idx] = np.nan

    v = v.astype(float)
    idx = v <= 1
    v.loc[idx] = v[idx] * 100.0
    return v


# Temperature: map Fahrenheit to Celsius, including ambiguous values from 50 to 80.
def clean_temperature(df):
    v = df.value.astype(float).copy()
    idx = (
        df.valueuom.fillna("").apply(lambda s: "F" in s.lower())
        | df.mimic_label.apply(lambda s: "F" in s.lower())
        | (v >= 79)
    )
    v.loc[idx] = (v[idx] - 32) * 5.0 / 9
    return v


clean_fns = {
    "Diastolic Blood Pressure": clean_dbp,
    "Systolic Blood Pressure": clean_sbp,
    "Fingerstick Glucose": clean_lab,
    "Serum Glucose": clean_lab,
    "Arterial pH": clean_lab,
    "Body Temperature": clean_temperature,
    "Oxygen Saturation": clean_o2sat,
    "Serum Hematocrit": clean_o2sat,
    "Creatinine": clean_lab,
    "Arterial Base Excess": clean_lab,
    "Magnesium": clean_lab,
    "Ionized Calcium": clean_lab,
    "White Blood Cell Count": clean_lab,
    "Hemoglobin": clean_lab,
    "Platelet Count": clean_lab,
    "Blood Urea Nitrogen": clean_lab,
    "Anion Gap": clean_lab,
}


def clean_events(events):
    global clean_fns
    for var_name, clean_fn in clean_fns.items():
        idx = events.predictor == var_name
        try:
            events.loc[idx, "value"] = clean_fn(events[idx])
        except Exception as e:
            import traceback

            print("Exception in clean_events:", clean_fn.__name__, e)
            print(traceback.format_exc())
            print("number of rows:", np.sum(idx))
            print("values:", events[idx])
            exit()
    return events.loc[events.value.notnull()]

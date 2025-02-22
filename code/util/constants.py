import json
from os.path import isfile

TR = 2
EN, CN, FR = "EN", "CN", "FR"

filename = "mats/subject_run_mapping.json"
if not isfile(filename):
    filename = "../" + filename
with open(filename, "r") as f:
    SUB_TO_RUN = json.load(f)

LANGS = ("EN", "CN", "FR")

RAW_BOLD_SLICES = dict(EN=slice(4, -4), CN=slice(2, -2), FR=slice(1, -1))

RUNS = (1, 2, 3, 4, 5, 6, 7, 8, 9)
N_RUNS = 9

TRIAL_TRS = {
    "EN": [278, 294, 336, 299, 261, 339, 321, 288, 364],
    "CN": [283, 322, 322, 307, 293, 392, 364, 293, 401],
    "FR": [307, 324, 352, 313, 291, 376, 330, 292, 334],
}

SUBS_EN = (
    "EN057",
    "EN058",
    "EN059",
    "EN061",
    "EN062",
    "EN063",
    "EN064",
    "EN065",
    "EN067",
    "EN068",
    "EN069",
    "EN070",
    "EN072",
    "EN073",
    "EN074",
    "EN075",
    "EN076",
    "EN077",
    "EN078",
    "EN079",
    "EN081",
    "EN082",
    "EN083",
    "EN084",
    "EN086",
    "EN087",
    "EN088",
    "EN089",
    "EN091",
    "EN092",
    "EN093",
    "EN094",
    "EN095",
    "EN096",
    "EN097",
    "EN098",
    "EN099",
    "EN100",
    "EN101",
    "EN103",
    "EN104",
    "EN105",
    "EN106",
    "EN108",
    "EN109",
    "EN110",
    "EN113",
    "EN114",
    "EN115",
)
SUBS_CN = (
    "CN001",
    "CN002",
    "CN003",
    "CN004",
    "CN005",
    "CN006",
    "CN007",
    "CN008",
    "CN009",
    "CN010",
    "CN011",
    "CN013",
    "CN014",
    "CN015",
    "CN016",
    "CN017",
    "CN018",
    "CN019",
    "CN020",
    "CN021",
    "CN022",
    "CN023",
    "CN024",
    "CN025",
    "CN026",
    "CN027",
    "CN028",
    "CN029",
    "CN030",
    "CN031",
    "CN032",
    "CN033",
    "CN034",
    "CN036",
    "CN037",
)

SUBS_FR = (
    "FR001",
    "FR002",
    "FR003",
    "FR004",
    "FR005",
    "FR006",
    "FR007",
    "FR008",
    "FR009",
    "FR010",
    "FR011",
    "FR012",
    "FR013",
    "FR014",
    "FR015",
    "FR016",
    "FR017",
    "FR018",
    "FR019",
    "FR020",
    "FR022",
    "FR023",
    "FR024",
    "FR025",
    "FR026",
    "FR028",
    "FR029",
    "FR030",
)

SUBS = {
    "EN": SUBS_EN,
    "CN": SUBS_CN,
    "FR": SUBS_FR,
}

import time
import json
import requests
import pandas as pd

langs_df = pd.read_csv('langs.csv')

url = "https://glottolog.org/resource/languoid/id/%s.json"

records = []
for _, lang_sr in langs_df.iterrows():
    print(lang_sr['code'])
    json_text = requests.get(url % lang_sr['glottocode']).text
    lang_dict = json.loads(json_text)
    entry = dict(code=lang_sr['code'], name=lang_sr['name'], glottocode=lang_dict['id'], iso_code=lang_dict['iso639-3'], full_name=lang_dict['name'])
    for i, family in enumerate(lang_dict['classification'], 1):
        entry[f'level{i}'] = family['name']
    records.append(entry)
    time.sleep(1)

glotto_df = pd.DataFrame(records)
glotto_df.sort_values(glotto_df.columns[5:].to_list(), inplace=True)
glotto_df.to_csv('langs_glotto.csv', index=False)


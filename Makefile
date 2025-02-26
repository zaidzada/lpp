install:
	conda create -n lpp -c conda-forge datalad
	datalad install https://github.com/OpenNeuroDatasets/ds003643.git
	datalad get -d ds003643 ds003643/stimuli
	datalad get -d ds003643 ds003643/annotation
	pip install torch torchaudio nilearn ipykernel matplotlib himalaya natsort surfplot transformers ipywidgets ipympl tiktoken protobuf sentencepiece nltk voxelwise_tutorials accelerate simalign
	# NOTE install surfplot latest version from GitHub
	conda install mesalib --channel conda-forge --override-channels --freeze-installed
	# search for vtk using `conda search vtk` and then find the build with omesa
	conda install vtk==9.3.1=osmesa_py312hf4758c4_114 --channel conda-forge --override-channels --freeze-installed

misc:
	singularity build fmriprep-24.1.1.simg docker://nipreps/fmriprep:24.1.1
	singularity build mriqc-24.0.2.simg docker://nipreps/mriqc:23.0.2

clean:
	# takes 2:30 hrs
	python code/derive_cleaned.py

atlas:
	# takes 0:30 hrs
	python code/derive_atlas.py

groups:
	python code/derive_groups.py
	python code/derive_groups.py --root=derivatives/cleaned --space=fsaverage6

isc:
	python code/isc-sentence.py
	# python code/isc-temporal.py

# NOTE run sentence_align notebook
align:
	python code/align_langs.py

bert_embs:
	python code/features_bert.py -l EN -a bert-english -m google-bert/bert-base-uncased
	python code/features_bert.py -l CN -a bert-chinese -m google-bert/bert-base-chinese
	python code/features_bert.py -l FR -a bert-french -m dbmdz/bert-base-french-europeana-cased
	python code/features_bert.py -a bert-multi -m google-bert/bert-base-multilingual-uncased

bert_embs_across:
	python code/bert-across.py --input-language FR --model-language EN
	python code/bert-across.py --input-language EN --model-language FR

align_langs:
	python code/align_langs.py -f EN -t FR
	python code/align_langs.py -f FR -t EN

encode_audio:
	python code/encoding.py -m "spectral"
	# python code/encoding.py -m "whisper-large-v3"

encode_bert:
	python code/encoding.py -m "bert-english" -l EN --layer=11
	python code/encoding.py -m "bert-chinese" -l CN --layer=11
	python code/encoding.py -m "bert-french" -l FR --layer=11
	python code/encoding.py -m "bert-english" -l EN --layer=0
	python code/encoding.py -m "bert-chinese" -l CN --layer=0
	python code/encoding.py -m "bert-french" -l FR --layer=0

encode_bert_multi:
	python code/encoding.py -m "bert-multi" --layer=11
	python code/encoding.py -m "bert-multi" --layer=0

# re-referencing, aligns embeddings first and then trains:
enc_across:
	python code/encoding.py -m "bert-base-french-europeana-cased" -r FR -l EN --layer=0
	python code/encoding.py -m "bert-base-french-europeana-cased" -r FR -l EN --layer=11

	python code/encoding.py -m "bert-base-uncased" -r EN -l FR --layer=0
	python code/encoding.py -m "bert-base-uncased" -r EN -l FR --layer=11

enc_across_mbert:
	python code/encoding.py -m "bert-base-multilingual-uncased" -r FR -l EN --suffix _fr --layer=11
	python code/encoding.py -m "bert-base-multilingual-uncased" -r EN -l FR --suffix _en --layer=11

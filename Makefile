install:
	conda create -n lpp -c conda-forge datalad
	pip install torch torchaudio nilearn ipykernel matplotlib seaborn himalaya natsort surfplot transformers ipywidgets ipympl tiktoken protobuf sentencepiece nltk voxelwise_tutorials accelerate simalign neuromaps librosa pyphen plotly umap-learn openai spacy anytree
	# TODO install surfplot latest version from GitHub
	conda install mesalib --channel conda-forge --override-channels --freeze-installed
	# NOTE: search for vtk using `conda search vtk` and then find the build with omesa
	conda install vtk==9.3.1=osmesa_py312hf4758c4_114 --channel conda-forge --override-channels --freeze-installed

fetch:
	datalad install https://github.com/OpenNeuroDatasets/ds003643.git
	datalad get -d ds003643 ds003643/stimuli
	datalad get -d ds003643 ds003643/annotation
	datalad get -d ds003643 ds003643/derivatives
	# rsync -av 'zzada@scotty.pni.princeton.edu:/jukebox/scratch/zzada/lpp/ds003643/derivatives/sub-CN021'  ds003643/derivatives/
	# rsync -av zzada@scotty.pni.princeton.edu:/jukebox/scratch/zzada/lpp/ds003643/derivatives/tedana-warped/  ds003643/derivatives/fmriprep/derivatives/tedana/
	# rsync -av -n --include='*/' --include="*space-MNI152NLin2009cAsym_desc-brain_mask.nii.gz" --exclude="*" zzada@scotty.pni.princeton.edu:/jukebox/scratch/zzada/lpp/ds003643/derivatives/fmriprep  derivatives/

# transcribe
transcribe:
	# conda activate whisperx
	whisperx --model large-v3 --language en --output_dir --return_char_alignments  --output_format json ds003643/annotation/whisperx ds003643/stimuli/task-lppEN_section*.wav 
	whisperx --model large-v3 --language zh --output_dir --return_char_alignments  --output_format json ds003643/annotation/whisperx ds003643/stimuli/task-lppCN_section*.wav 
	whisperx --model large-v3 --language fr --output_dir --return_char_alignments  --output_format json ds003643/annotation/whisperx ds003643/stimuli/task-lppFR_section*.wav 

# confound regression
# ---------------------
clean_fs:
	# takes 2:30 hrs
	python code/derive_cleaned.py --space fsaverage6 --root ds003643/derivatives/fmriprep

clean_mni:
	python code/derive_cleaned.py --space MNI152NLin2009cAsym --root ds003643/derivatives/fmriprep

clean_afni:
	python code/derive_cleaned.py --space MNIColin27native --root ds003643/derivatives/afni --desc preproc -l FR


# downsample to an atlas
# ---------------------
atlas_fs:
	python code/derive_atlas.py --space fsaverage6 --root ds003643/derivatives/fmriprep/derivatives/cleaned

atlas_ted:
	python code/derive_atlas.py --space MNI152NLin2009cAsym --root ds003643/derivatives/fmriprep/derivatives/tedana

atlas_afni:
	python code/derive_atlas.py --space MNIColin27native --root ds003643/derivatives/afni --desc preproc
	# sbatch --job-name=dsp --mem=8G --time=02:35:00 code/slurm.sh -- code/derive_atlas.py --space MNIColin27 --root ds003643/derivatives/afni -l EN
	# sbatch --job-name=dsp --mem=8G --time=02:00:00 code/slurm.sh -- code/derive_atlas.py --space MNIColin27 --root ds003643/derivatives/afni -l CN
	# sbatch --job-name=dsp --mem=8G --time=02:00:00 code/slurm.sh -- code/derive_atlas.py --space MNIColin27 --root ds003643/derivatives/afni -l FR


# make groups
# -----------
group_fs:
	python code/derive_groups.py --space fsaverage6 --root ds003643/derivatives/fmriprep/derivatives/cleaned
	python code/derive_groups.py --space fsaverage6 --root ds003643/derivatives/fmriprep/derivatives/cleaned/derivatives/downsampled --numpy

group_afni:
	python code/derive_groups.py --space MNIColin27native --root ds003643/derivatives/afni --desc preproc
	python code/derive_groups.py --space MNIColin27native --root ds003643/derivatives/afni/derivatives/cleaned --desc cleaned
	python code/derive_groups.py --space MNIColin27 --root ds003643/derivatives/afni/derivatives/downsampled --numpy

group_ted:
	python code/derive_groups.py --space MNI152NLin2009cAsym --root ds003643/derivatives/fmriprep/derivatives/tedana
	python code/derive_groups.py --space MNI152NLin2009cAsym --root ds003643/derivatives/fmriprep/derivatives/tedana/derivatives/downsampled


# calc ISC
# -----------
isc_fs:
	python code/isc_temporal.py --space fsaverage6 --root ds003643/derivatives/fmriprep/derivatives/cleaned
	python code/isc_temporal.py --space fsaverage6 --root ds003643/derivatives/fmriprep/derivatives/cleaned/derivatives/downsampled

isc_afni:
	python code/isc_temporal.py --space MNIColin27 --root ds003643/derivatives/afni
	python code/isc_temporal.py --space MNIColin27native --root ds003643/derivatives/afni --desc preproc
	python code/isc_temporal.py --space MNIColin27native --root ds003643/derivatives/afni/derivatives/cleaned
	python code/isc_temporal.py --space MNIColin27 --root ds003643/derivatives/afni/derivatives/downsampled --numpy

isc_ted:
	python code/isc_temporal.py --space MNI152NLin2009cAsym --root ds003643/derivatives/fmriprep/derivatives/tedana
	python code/isc_temporal.py --space MNI152NLin2009cAsym --root ds003643/derivatives/fmriprep/derivatives/tedana/derivatives/downsampled --numpy

isc_sentence:
	python code/isc_sentence.py --space MNIColin27native --desc preproc --root ds003643/derivatives/afni --numpy
	python code/isc_sentence.py --space MNIColin27 --desc schaefer1k --root ds003643/derivatives/afni/derivatives/downsampled --numpy
	python code/isc_sentence.py --space schaefer1k --root ds003643/derivatives/fmriprep/derivatives/cleaned/derivatives/downsampled


# align langs
# -----------
align:
	# NOTE run sentence_align notebook
	python code/align_langs.py
	python code/align_langs.py -f EN -t FR
	python code/align_langs.py -f FR -t EN


# feature and embedding extraction
# --------------------------------
bert_embs:
	python code/features_bert.py -l EN -a bert-english -m google-bert/bert-base-cased
	python code/features_bert.py -l CN -a bert-chinese -m google-bert/bert-base-chinese
	python code/features_bert.py -l FR -a bert-french -m dbmdz/bert-base-french-europeana-cased
	python code/features_bert.py -a bert-multi -m google-bert/bert-base-multilingual-cased

bert_embs_untrained:
	python code/features_bert.py -l EN -a bert-en-untrained -m google-bert/bert-base-cased --untrained
	python code/features_bert.py -l CN -a bert-cn-untrained -m google-bert/bert-base-chinese --untrained
	python code/features_bert.py -l FR -a bert-fr-untrained -m dbmdz/bert-base-french-europeana-cased --untrained
	# python code/features_bert.py -a bert-untrained -m google-bert/bert-base-multilingual-cased --untrained

# 10 min each
mbert_embs:
	python code/features_mbert.py -l ALB ARA ARM BEN BOS BUL BUR CAT HRV CZE DAN DUT EST FIN GEO GER GRE GUJ HIN HUN ISL IND ITA JPN KAN KAZ KOR LAV LIT MAC MAY MAL MAR MON NOR PER POL POR PAN RUM RUS SRP SLO SLV SPA SWA SWE TGL TAM TEL THA TUR UKR URD VIE
	# python code/features_mbert.py --untrained -a bert-untrained -l ALB ARA ARM BEN BOS BUL BUR CAT HRV CZE DAN DUT EST FIN GEO GER GRE GUJ HIN HUN ISL IND ITA JPN KAN KAZ KOR LAV LIT MAC MAY MAL MAR MON NOR PER POL POR PAN RUM RUS SRP SLO SLV SPA SWA SWE TGL TAM TEL THA TUR UKR URD VIE

# AMH and SOM not in BERT
# ALB ARA ARM BEN BOS BUL BUR CAT HRV CZE DAN DUT EST FIN GEO GER GRE GUJ HIN HUN ISL IND ITA JPN KAN KAZ KOR LAV LIT MAC MAY MAL MAR MON NOR PER POL POR PAN RUM RUS SRP SLO SLV SPA SWA SWE TGL TAM TEL THA TUR UKR URD VIE
translate:
	python code/gpt_translate.py -l ...

# large takes ~20 min, medium ~10 min
# needs 16G mem at least
whisper_embs:
	python code/features_whisper.py -m 'openai/whisper-large-v3' -a whisper-large
	python code/features_whisper.py -m 'openai/whisper-large-v3' -a whisper-untrained --untrained
	# python code/features_whisper.py -m 'openai/whisper-medium' -a whisper-medium
	# python code/features_whisper.py -m 'openai/whisper-medium.en' -a whisper-english -l EN

seamless:
	python code/features_seamless.py -m facebook/seamless-m4t-v2-large -a seamless-large

bert_embs_across:
	python code/bert-across.py --input-language FR --model-language EN
	python code/bert-across.py --input-language EN --model-language FR

# encoding
# --------------------------------
encode_spectral:
	python code/encoding.py -m spectral --space fsaverage6 --root ds003643/derivatives/fmriprep/derivatives/cleaned/derivatives/downsampled
	python code/encoding.py -m spectral --space MNIColin27 --root ds003643/derivatives/afni/derivatives/downsampled --desc schaefer1k --numpy
	python code/encoding.py -m spectral --space MNIColin27native --root ds003643/derivatives/afni/derivatives/downsampled --desc schaefer1k --numpy

# took 35 min
encode_spectral_afni:
	python code/encoding.py -m spectral --space MNIColin27native --root ds003643/derivatives/afni --desc preproc

# took 60 min
encode_bert:
# 	python code/encoding.py -m bert-english -l EN --layer=0 --space MNIColin27native --root ds003643/derivatives/afni --desc preproc
# 	python code/encoding.py -m bert-french -l FR --layer=0 --space MNIColin27native --root ds003643/derivatives/afni --desc preproc
	python code/encoding.py -m bert-chinese -l CN --layer=0 --space MNIColin27native --root ds003643/derivatives/afni --desc preproc
# 	python code/encoding.py -m bert-multi --layer=11 --space MNIColin27native --root ds003643/derivatives/afni --desc preproc --save-model

# took 60 min
encode_bert_untrained:
	python code/encoding.py -m bert-en-untrained -l EN --layer=11 --space MNIColin27native --root ds003643/derivatives/afni --desc preproc
	python code/encoding.py -m bert-fr-untrained -l FR --layer=11 --space MNIColin27native --root ds003643/derivatives/afni --desc preproc
	python code/encoding.py -m bert-cn-untrained -l CN --layer=11 --space MNIColin27native --root ds003643/derivatives/afni --desc preproc
	# python code/encoding.py -m bert-multi --layer=11 --space MNIColin27native --root ds003643/derivatives/afni --desc preproc --save-model

encode_bert_multi:
	sbatch --job-name=mlt --mem=8G --time=100 --array=0-111 code/slurm.sh -- code/encoding_mbert.py -m bert-multi --layer=11 --space MNIColin27native --root ds003643/derivatives/afni --desc preproc -t ALB ARA ARM BEN BOS BUL BUR CAT HRV CZE DAN DUT EST FIN GEO GER GRE GUJ HIN HUN ISL IND ITA JPN KAN KAZ KOR LAV LIT MAC MAY MAL MAR MON NOR PER POL POR PAN RUM RUS SRP SLO SLV SPA SWA SWE TGL TAM TEL THA TUR UKR URD VIE

encode_bert_multi_untrained:
	sbatch --job-name=mlt --mem=8G --time=100 --array=0-111 code/slurm.sh -- code/encoding_mbert.py -m bert-multi --layer=11 --target-modelname bert-untrained --space MNIColin27native --root ds003643/derivatives/afni --desc preproc -t ALB ARA ARM BEN BOS BUL BUR CAT HRV CZE DAN DUT EST FIN GEO GER GRE GUJ HIN HUN ISL IND ITA JPN KAN KAZ KOR LAV LIT MAC MAY MAL MAR MON NOR PER POL POR PAN RUM RUS SRP SLO SLV SPA SWA SWE TGL TAM TEL THA TUR UKR URD VIE
	
encode_bert_multi_token:
	python code/encoding_mbert_token.py -m bert-multi --layer=11 --space MNIColin27native --root ds003643/derivatives/afni --desc preproc --numpy

# evaluate encoding across languages
# --------------------------------

# takes less than 15 min
encode_sents:
	python code/encoding_sentence.py --space MNIColin27native --root ds003643/derivatives/afni --desc preproc --numpy -m uBERT
	python code/encoding_sentence.py --space MNIColin27native --root ds003643/derivatives/afni --desc preproc --numpy -m mBERT
	python code/encoding_sentence.py --space MNIColin27native --root ds003643/derivatives/afni --desc preproc --numpy -m spectral
	python code/encoding_sentence.py --space MNIColin27native --root ds003643/derivatives/afni --desc preproc --numpy -m whisper
	python code/encoding_sentence.py --space MNIColin27native --root ds003643/derivatives/afni --desc preproc --numpy -m whisper-english --source-lang EN

# takes less than 15 min
encode_sents_untrained:
	python code/encoding_sentence.py --space MNIColin27native --root ds003643/derivatives/afni --desc preproc --numpy -m uBERT-untrained

encode_per_sentence:
	python code/encoding_per_sentence.py --space MNIColin27native --root ds003643/derivatives/afni --desc preproc --numpy -m uBERT


# encoding multiple feature spaces
# --------------------------------

# takes ~ 8min per subject with whisper-large
encode_whisper_afni:
	sbatch --job-name=enc --mem=8G --time=06:05:00 --gres=gpu:1 code/slurm.sh -- \
		code/encoding_banded.py -m whisper-large --layer=16 -l EN --space MNIColin27native --root ds003643/derivatives/afni --desc preproc
	sbatch --job-name=enc --mem=10G --time=04:45:00 --gres=gpu:1 code/slurm.sh -- \
		code/encoding_banded.py -m whisper-large --layer=16 -l CN --space MNIColin27native --root ds003643/derivatives/afni --desc preproc
	sbatch --job-name=enc --mem=8G --time=03:45:00 --gres=gpu:1 code/slurm.sh -- \
		code/encoding_banded.py -m whisper-large --layer=16 -l FR --space MNIColin27native --root ds003643/derivatives/afni --desc preproc

encode_seamless_afni:
	sbatch --job-name=enc --mem=8G --time=06:15:00 --gres=gpu:1 code/slurm.sh -- \
		code/encoding_banded.py -m seamless-large --layer=12 -l EN --space MNIColin27native --root ds003643/derivatives/afni --desc preproc
	sbatch --job-name=enc --mem=8G --time=04:00:00 --gres=gpu:1 code/slurm.sh -- \
		code/encoding_banded.py -m seamless-large --layer=12 -l CN --space MNIColin27native --root ds003643/derivatives/afni --desc preproc
	sbatch --job-name=enc --mem=8G --time=03:45:00 --gres=gpu:1 code/slurm.sh -- \
		code/encoding_banded.py -m seamless-large --layer=12 -l FR --space MNIColin27native --root ds003643/derivatives/afni --desc preproc

# tplnew = image.resample_to_img("mats/tpl-MNIColin27_desc-brain_mask.nii.gz", bold_path, interpolation="nearest", copy_header=True, force_resample=False)

# OLD STUFF
# ---------
translate_seamless:
	sbatch --job-name=trs --mem=8G --time=02:00:00 --gres=gpu:1 --partition=mig code/slurm.sh -- code/translate.py -l afr amh arb ary arz asm azj
	sbatch --job-name=trs --mem=8G --time=02:00:00 --gres=gpu:1 --partition=mig code/slurm.sh -- code/translate.py -l bel ben bos bul cat ceb ces
	sbatch --job-name=trs --mem=8G --time=02:00:00 --gres=gpu:1 --partition=mig code/slurm.sh -- code/translate.py -l ckb cmn cmn_Hant cym dan deu ell
	sbatch --job-name=trs --mem=8G --time=02:00:00 --gres=gpu:1 --partition=mig code/slurm.sh -- code/translate.py -l eng est eus fin fra fuv gaz
	sbatch --job-name=trs --mem=8G --time=02:00:00 --gres=gpu:1 --partition=mig code/slurm.sh -- code/translate.py -l gle glg guj heb hin hrv hun
	sbatch --job-name=trs --mem=8G --time=02:00:00 --gres=gpu:1 --partition=mig code/slurm.sh -- code/translate.py -l hye ibo ind isl ita jav jpn
	sbatch --job-name=trs --mem=8G --time=02:00:00 --gres=gpu:1 --partition=mig code/slurm.sh -- code/translate.py -l kan kat kaz khk khm kir kor
	sbatch --job-name=trs --mem=8G --time=02:00:00 --gres=gpu:1 --partition=mig code/slurm.sh -- code/translate.py -l lao lit lug luo lvs mai mal
	sbatch --job-name=trs --mem=8G --time=02:00:00 --gres=gpu:1 --partition=mig code/slurm.sh -- code/translate.py -l mar mkd mlt mni mya nld nno
	sbatch --job-name=trs --mem=8G --time=02:00:00 --gres=gpu:1 --partition=mig code/slurm.sh -- code/translate.py -l nob npi nya ory pan pbt pes
	sbatch --job-name=trs --mem=8G --time=02:00:00 --gres=gpu:1 --partition=mig code/slurm.sh -- code/translate.py -l pol por ron rus sat slk slv
	sbatch --job-name=trs --mem=8G --time=02:00:00 --gres=gpu:1 --partition=mig code/slurm.sh -- code/translate.py -l sna snd som spa srp swe swh
	sbatch --job-name=trs --mem=8G --time=02:00:00 --gres=gpu:1 --partition=mig code/slurm.sh -- code/translate.py -l tam tel tgk tgl tha tur ukr
	sbatch --job-name=trs --mem=8G --time=02:00:00 --gres=gpu:1 --partition=mig code/slurm.sh -- code/translate.py -l urd uzn vie yor yue zlm zul


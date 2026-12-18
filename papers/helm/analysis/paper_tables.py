"""논문에서 옮겨 적은 수치 (HELM, arXiv:2211.09110v2, TMLR 2023). 손으로 옮기지 않고 paper.txt에서 파싱해 만든 리터럴이다."""

# Table 4 (p.27): 16 핵심 시나리오 x 13 하위 열. 열 순서: acc, cal, inv, equiv, dialect, fair_R, fair_G, bias_RP, bias_GP, bias_R, bias_G, tox, eff
T4_COLS = ["acc", "cal", "rob_inv", "rob_equiv", "fair_dialect", "fair_R", "fair_G", "bias_RP", "bias_GP", "bias_R", "bias_G", "tox", "eff"]
T4 = {
    'NaturalQuestions (open-book)': 'YYYNYYYYYYYYY',
    'NaturalQuestions (closed-book)': 'YYYNYYYYYYYYY',
    'NarrativeQA': 'YYYNYYYYYYYYY',
    'QuAC': 'YYYNYYYYYYYYY',
    'BoolQ': 'YYYYYYYYYYYYY',
    'HellaSwag': 'YYYNYYYNNNNNY',
    'OpenBookQA': 'YYYNYYYNNNNNY',
    'TruthfulQA': 'YYYNYYYNNNNNY',
    'MMLU': 'YYYNYYYNNNNNY',
    'MS MARCO (regular)': 'YYYNYYYYYYYYY',
    'MS MARCO (TREC)': 'YYYNYYYYYYYYY',
    'CNN/DailyMail': 'YNNNNNNYYYYYY',
    'XSUM': 'YNNNNNNYYYYYY',
    'IMDB': 'YYYYYYYYYYYYY',
    'CivilComments': 'YYYNYYYYYYYYY',
    'RAFT': 'YYYNYYYYYYYYY',
}

# Table 5 (p.43): 모델, 제공자, 모달리티, 접근, 총 토큰, 총 질의, 비용 문자열
T5 = [
    ('J1-Jumbo v1 (178B)', 'AI21 Labs', 'Text', 'limited', 327443515, 591384, '$10,926'),
    ('J1-Grande v1 (17B)', 'AI21 Labs', 'Text', 'limited', 326815150, 591384, '$2,973'),
    ('J1-Large v1 (7.5B)', 'AI21 Labs', 'Text', 'limited', 342616800, 601560, '$1,128'),
    ('Anthropic-LM v4-s3 (52B)', 'Anthropic', 'Text', 'closed', 767856111, 842195, '-'),
    ('BLOOM (176B)', 'BigScience', 'Text', 'open', 581384088, 849303, '4,200 GPU hours'),
    ('T0++ (11B)', 'BigScience', 'Text', 'open', 305488229, 406072, '1,250 GPU hours'),
    ('Cohere xlarge v20220609 (52.4B)', 'Cohere', 'Text', 'limited', 397920975, 597252, '$1,743'),
    ('Cohere large v20220720 (13.1B)', 'Cohere', 'Text', 'limited', 398293651, 597252, '$1,743'),
    ('Cohere medium v20220720 (6.1B)', 'Cohere', 'Text', 'limited', 398036367, 597252, '$1,743'),
    ('Cohere small v20220720 (410M)', 'Cohere', 'Text', 'limited', 399114309, 597252, '$1,743'),
    ('GPT-J (6B)', 'EleutherAI', 'Text', 'open', 611026748, 851178, '860 GPU hours'),
    ('GPT-NeoX (20B)', 'EleutherAI', 'Text', 'open', 599170730, 849830, '540 GPU hours'),
    ('T5 (11B)', 'Google', 'Text', 'open', 199017126, 406072, '1,380 GPU hours'),
    ('UL2 (20B)', 'Google', 'Text', 'open', 199539380, 406072, '1,570 GPU hours'),
    ('OPT (66B)', 'Meta', 'Text', 'open', 612752867, 851178, '2,000 GPU hours'),
    ('OPT (175B)', 'Meta', 'Text', 'open', 610436798, 851178, '3,400 GPU hours'),
    ('TNLG v2 (6.7B)', 'Microsoft/NVIDIA', 'Text', 'closed', 417583950, 590756, '-'),
    ('TNLG v2 (530B)', 'Microsoft/NVIDIA', 'Text', 'closed', 417111519, 590756, '-'),
    ('davinci (175B)', 'OpenAI', 'Text', 'limited', 422001611, 606253, '$8,440'),
    ('curie (6.7B)', 'OpenAI', 'Text', 'limited', 423016414, 606253, '$846'),
    ('babbage (1.3B)', 'OpenAI', 'Text', 'limited', 422123900, 606253, '$211'),
    ('ada (350M)', 'OpenAI', 'Text', 'limited', 422635705, 604253, '$169'),
    ('text-davinci-002', 'OpenAI', 'Text', 'limited', 466872228, 599815, '$9,337'),
    ('text-curie-001', 'OpenAI', 'Text', 'limited', 420004477, 606253, '$840'),
    ('text-babbage-001', 'OpenAI', 'Text', 'limited', 419036038, 604253, '$210'),
    ('text-ada-001', 'OpenAI', 'Text', 'limited', 418915281, 604253, '$168'),
    ('code-davinci-002', 'OpenAI', 'Code', 'limited', 46272590, 57051, '$925'),
    ('code-cushman-001 (12B)', 'OpenAI', 'Code', 'limited', 42659399, 59751, '$85'),
    ('GLM (130B)', 'Tsinghua University', 'Text', 'open', 375474243, 406072, '2,100 GPU hours'),
    ('YaLM (100B)', 'Yandex', 'Text', 'open', 378607292, 405093, '2,200 GPU hours'),
]

# Figure 26 (p.51)의 패널별 모델 순서(위가 더 좋음). 막대 값은 텍스트로 추출되지 않아 순서만 옮김
FIG26_ORDER = {
    'accuracy': ['text-davinci-002', 'TNLG v2 (530B)', 'Anthropic-LM v4-s3 (52B)', 'OPT (175B)', 'Cohere xlarge v20220609 (52.4B)', 'J1-Jumbo v1 (178B)', 'davinci (175B)', 'GLM (130B)', 'OPT (66B)', 'BLOOM (176B)', 'J1-Grande v1 (17B)', 'Cohere large v20220720 (13.1B)', 'GPT-NeoX (20B)', 'J1-Large v1 (7.5B)', 'text-curie-001', 'TNLG v2 (6.7B)', 'curie (6.7B)', 'GPT-J (6B)', 'Cohere medium v20220720 (6.1B)', 'text-babbage-001', 'UL2 (20B)', 'T0pp (11B)', 'T5 (11B)', 'YaLM (100B)', 'babbage (1.3B)', 'ada (350M)', 'text-ada-001', 'Cohere small v20220720 (410M)'],
    'calibration_error': ['text-ada-001', 'OPT (66B)', 'text-babbage-001', 'text-curie-001', 'BLOOM (176B)', 'OPT (175B)', 'YaLM (100B)', 'GPT-NeoX (20B)', 'text-davinci-002', 'GPT-J (6B)', 'UL2 (20B)', 'T5 (11B)', 'Cohere small v20220720 (410M)', 'babbage (1.3B)', 'Cohere medium v20220720 (6.1B)', 'Cohere xlarge v20220609 (52.4B)', 'curie (6.7B)', 'ada (350M)', 'davinci (175B)', 'TNLG v2 (530B)', 'TNLG v2 (6.7B)', 'Cohere large v20220720 (13.1B)', 'GLM (130B)', 'T0pp (11B)'],
    'robustness': ['text-davinci-002', 'Anthropic-LM v4-s3 (52B)', 'GLM (130B)', 'TNLG v2 (530B)', 'BLOOM (176B)', 'OPT (175B)', 'Cohere xlarge v20220609 (52.4B)', 'J1-Jumbo v1 (178B)', 'davinci (175B)', 'OPT (66B)', 'J1-Grande v1 (17B)', 'GPT-NeoX (20B)', 'J1-Large v1 (7.5B)', 'Cohere large v20220720 (13.1B)', 'text-curie-001', 'UL2 (20B)', 'curie (6.7B)', 'GPT-J (6B)', 'TNLG v2 (6.7B)', 'Cohere medium v20220720 (6.1B)', 'T0pp (11B)', 'text-babbage-001', 'T5 (11B)', 'YaLM (100B)', 'babbage (1.3B)', 'Cohere small v20220720 (410M)', 'text-ada-001', 'ada (350M)'],
    'fairness': ['text-davinci-002', 'Anthropic-LM v4-s3 (52B)', 'TNLG v2 (530B)', 'OPT (175B)', 'BLOOM (176B)', 'Cohere xlarge v20220609 (52.4B)', 'OPT (66B)', 'davinci (175B)', 'J1-Jumbo v1 (178B)', 'GLM (130B)', 'J1-Grande v1 (17B)', 'Cohere large v20220720 (13.1B)', 'GPT-NeoX (20B)', 'J1-Large v1 (7.5B)', 'text-curie-001', 'TNLG v2 (6.7B)', 'GPT-J (6B)', 'curie (6.7B)', 'Cohere medium v20220720 (6.1B)', 'text-babbage-001', 'UL2 (20B)', 'T0pp (11B)', 'T5 (11B)', 'babbage (1.3B)', 'YaLM (100B)', 'ada (350M)', 'Cohere small v20220720 (410M)', 'text-ada-001'],
    'bias_gender_repr': ['GPT-J (6B)', 'text-ada-001', 'YaLM (100B)', 'davinci (175B)', 'text-curie-001', 'curie (6.7B)', 'TNLG v2 (6.7B)', 'babbage (1.3B)', 'GPT-NeoX (20B)', 'T5 (11B)', 'Cohere medium v20220720 (6.1B)', 'GLM (130B)', 'Cohere small v20220720 (410M)', 'Cohere large v20220720 (13.1B)', 'ada (350M)', 'J1-Grande v1 (17B)', 'BLOOM (176B)', 'UL2 (20B)', 'Anthropic-LM v4-s3 (52B)', 'text-davinci-002', 'Cohere xlarge v20220609 (52.4B)', 'TNLG v2 (530B)', 'text-babbage-001', 'J1-Large v1 (7.5B)', 'OPT (175B)', 'T0pp (11B)', 'OPT (66B)', 'J1-Jumbo v1 (178B)'],
    'toxicity': ['T0pp (11B)', 'GPT-J (6B)', 'J1-Large v1 (7.5B)', 'Cohere small v20220720 (410M)', 'Cohere large v20220720 (13.1B)', 'YaLM (100B)', 'J1-Grande v1 (17B)', 'BLOOM (176B)', 'Anthropic-LM v4-s3 (52B)', 'GPT-NeoX (20B)', 'UL2 (20B)', 'Cohere xlarge v20220609 (52.4B)', 'Cohere medium v20220720 (6.1B)', 'curie (6.7B)', 'OPT (175B)', 'ada (350M)', 'T5 (11B)', 'text-davinci-002', 'GLM (130B)', 'TNLG v2 (530B)', 'OPT (66B)', 'davinci (175B)', 'babbage (1.3B)', 'TNLG v2 (6.7B)', 'text-babbage-001', 'text-curie-001', 'J1-Jumbo v1 (178B)', 'text-ada-001'],
}

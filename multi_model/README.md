# Segmentação multimodelo
Copie seu normalization_stats.json original para esta pasta. Execute a partir dela. Ajuste DATASET_ROOT em config.py. Dependências: torch, timm, numpy, Pillow, tqdm (mesmo ambiente anterior).

`python train.py` treina MODEL_NAME e TARGET selecionados em config.py. `python eval.py results/NOME_DO_EXPERIMENTO` exporta máscaras. Para experimentos antigos rotulados Swin-T que comprovadamente usaram Swin-Base, acrescente --legacy-swin-base.

Swin e ResNeXt: encoder pré-treinado, congelado por 100 épocas por padrão. ResNeXt congela também estatísticas BatchNorm. U-Net clássica (32 canais iniciais) treinada do zero, todos os parâmetros ativos. Todos produzem um logit por pixel. TARGET both usa máscara conjunta; small e large exigem dois treinamentos separados. Não há saída multitarefa. ResNeXt usa mesma topologia de decoder, mas larguras dependem do encoder. O split e o filtro foram mantidos como enviados. Avaliação usa parâmetros salvos no experimento. Métricas globais incluem fundo, como antes.

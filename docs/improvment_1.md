ubuntu@pzenqzndi:~/Drive_new/roadwork_classifier_v1$   pkill -f "roadwork-v1 train --config conf/experiments/a6000_natix_proof.yaml"
ubuntu@pzenqzndi:~/Drive_new/roadwork_classifier_v1$   git pull
Username for 'https://github.com': si-36
Password for 'https://si-36@github.com': 
remote: Enumerating objects: 28, done.
remote: Counting objects: 100% (28/28), done.
remote: Compressing objects: 100% (4/4), done.
remote: Total 16 (delta 11), reused 16 (delta 11), pack-reused 0 (from 0)
Unpacking objects: 100% (16/16), 20.50 KiB | 4.10 MiB/s, done.
From https://github.com/Si-36/Drive_new
   9dcd8b1..86b7557  main       -> origin/main
Updating 9dcd8b1..86b7557
Fast-forward
 docs/bug.md                                                                | 674 +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
 docs/bug1.md                                                               | 445 +++++++++++++++++++++++++++++++++++++++++
 roadwork_classifier_v1/conf/experiments/a6000_natix_proof.yaml             |   2 +-
 roadwork_classifier_v1/src/roadwork_classifier_v1/train/pipeline.py        |   2 +-
 roadwork_classifier_v1/src/roadwork_classifier_v1/train/trainer_factory.py |  38 +++-
 roadwork_classifier_v1/tests/test_runtime_stage_helpers.py                 |  10 +-
 6 files changed, 1160 insertions(+), 11 deletions(-)
 create mode 100644 docs/bug.md
 create mode 100644 docs/bug1.md
ubuntu@pzenqzndi:~/Drive_new/roadwork_classifier_v1$   rm -rf "$ROADWORK_RUNS/a6000_natix_proof"
ubuntu@pzenqzndi:~/Drive_new/roadwork_classifier_v1$ ^[[200~  PYTHONPATH=src .venv/bin/roadwork-v1 train --config conf/experiments/a6000_natix_proof.yaml 2>&1 | tee "$ROADWORK_RUNS/proof.log"
: command not found
ubuntu@pzenqzndi:~/Drive_new/roadwork_classifier_v1$   PYTHONPATH=src .venv/bin/roadwork-v1 train --config conf/experiments/a6000_natix_proof.yaml 2>&1 | tee "$ROADWORK_RUNS/proof.log"
Using cache found in /home/ubuntu/roadwork_storage/cache/torch/hub/NVlabs_RADIO_main
Loading weights: 100%|██████████| 1096/1096 [00:00<00:00, 3811.98it/s]
{'loss': '0.3455', 'grad_norm': '2.979', 'learning_rate': '0.00015', 'epoch': '0.1738'}
{'loss': '0.2834', 'grad_norm': '8.891', 'learning_rate': '0.00015', 'epoch': '0.3475'}
{'loss': '0.3491', 'grad_norm': '7.711', 'learning_rate': '0.00015', 'epoch': '0.5213'}
{'loss': '0.4082', 'grad_norm': '2.047', 'learning_rate': '0.00015', 'epoch': '0.695'}
{'loss': '0.3133', 'grad_norm': '1.984', 'learning_rate': '0.000147', 'epoch': '0.8688'}
{'eval_loss': '0.02691', 'eval_accuracy': '0.9073', 'eval_balanced_accuracy': '0.8808', 'eval_mcc': '0.7242', 'eval_precision': '0.9588', 'eval_recall': '0.9244', 'eval_f1': '0.9413', 'eval_threshold': '0.5', 'eval_natix_reward': '0.6611', 'eval_tp': '489', 'eval_tn': '108', 'eval_fp': '21', 'eval_fn': '40', 'eval_auroc': '0.9504', 'eval_runtime': '60.93', 'eval_samples_per_second': '10.8', 'eval_steps_per_second': '2.708', 'epoch': '1'}
{'train_runtime': '752.3', 'train_samples_per_second': '6.118', 'train_steps_per_second': '0.191', 'train_loss': '0.3294', 'epoch': '1'}
100%|██████████| 144/144 [12:32<00:00,  5.22s/it]
100%|██████████| 165/165 [01:00<00:00,  2.75it/s]
Using cache found in /home/ubuntu/roadwork_storage/cache/torch/hub/NVlabs_RADIO_main
Loading weights: 100%|██████████| 1096/1096 [00:00<00:00, 4157.15it/s]
{'loss': '0.3295', 'grad_norm': '1.222', 'learning_rate': '0.0002801', 'epoch': '0.1738'}
{'loss': '0.2577', 'grad_norm': '1.542', 'learning_rate': '0.0002229', 'epoch': '0.3475'}
{'loss': '0.2115', 'grad_norm': '0.9007', 'learning_rate': '0.000145', 'epoch': '0.5213'}
{'loss': '0.2106', 'grad_norm': '0.7263', 'learning_rate': '6.9e-05', 'epoch': '0.695'}
{'loss': '0.2091', 'grad_norm': '0.6518', 'learning_rate': '1.691e-05', 'epoch': '0.8688'}
{'eval_loss': '0.02308', 'eval_accuracy': '0.9255', 'eval_balanced_accuracy': '0.9068', 'eval_mcc': '0.7773', 'eval_precision': '0.9688', 'eval_recall': '0.9376', 'eval_f1': '0.9529', 'eval_threshold': '0.46', 'eval_natix_reward': '0.7264', 'eval_tp': '496', 'eval_tn': '113', 'eval_fp': '16', 'eval_fn': '33', 'eval_auroc': '0.9613', 'eval_runtime': '50.45', 'eval_samples_per_second': '13.04', 'eval_steps_per_second': '3.27', 'epoch': '1'}
{'train_runtime': '405.7', 'train_samples_per_second': '11.35', 'train_steps_per_second': '0.355', 'train_loss': '0.2434', 'epoch': '1'}
100%|██████████| 144/144 [06:45<00:00,  2.82s/it]
100%|██████████| 165/165 [00:49<00:00,  3.31it/s]
Using cache found in /home/ubuntu/roadwork_storage/cache/torch/hub/NVlabs_RADIO_main
Loading weights: 100%|██████████| 1096/1096 [00:00<00:00, 4319.82it/s]
{'loss': '0.2061', 'grad_norm': '11.25', 'learning_rate': '0.0001241', 'epoch': '0.1738'}
{'loss': '0.3245', 'grad_norm': '6.212', 'learning_rate': '0.00015', 'epoch': '0.3475'}
{'loss': '0.3618', 'grad_norm': '4.114', 'learning_rate': '0.00015', 'epoch': '0.5213'}
{'loss': '0.3799', 'grad_norm': '3.14', 'learning_rate': '0.00015', 'epoch': '0.695'}
{'loss': '0.3445', 'grad_norm': '2.815', 'learning_rate': '0.00015', 'epoch': '0.8688'}
{'eval_loss': '0.04844', 'eval_accuracy': '0.8921', 'eval_balanced_accuracy': '0.8391', 'eval_mcc': '0.6649', 'eval_precision': '0.9387', 'eval_recall': '0.9263', 'eval_f1': '0.9324', 'eval_threshold': '0.65', 'eval_natix_reward': '0.617', 'eval_tp': '490', 'eval_tn': '97', 'eval_fp': '32', 'eval_fn': '39', 'eval_auroc': '0.9195', 'eval_runtime': '58.19', 'eval_samples_per_second': '11.31', 'eval_steps_per_second': '2.836', 'epoch': '1'}
{'loss': '0.3163', 'grad_norm': '4.734', 'learning_rate': '0.00015', 'epoch': '1.042'}
{'loss': '0.2442', 'grad_norm': '5.692', 'learning_rate': '0.00015', 'epoch': '1.215'}
{'loss': '0.2878', 'grad_norm': '7.246', 'learning_rate': '0.00015', 'epoch': '1.389'}
{'loss': '0.2819', 'grad_norm': '20.03', 'learning_rate': '0.00015', 'epoch': '1.563'}
{'loss': '0.2395', 'grad_norm': '4.238', 'learning_rate': '0.00015', 'epoch': '1.737'}
{'loss': '0.3171', 'grad_norm': '2.331', 'learning_rate': '0.00015', 'epoch': '1.911'}
{'eval_loss': '0.04124', 'eval_accuracy': '0.8678', 'eval_balanced_accuracy': '0.8035', 'eval_mcc': '0.5919', 'eval_precision': '0.925', 'eval_recall': '0.9093', 'eval_f1': '0.9171', 'eval_threshold': '0.33', 'eval_natix_reward': '0.5304', 'eval_tp': '481', 'eval_tn': '90', 'eval_fp': '39', 'eval_fn': '48', 'eval_auroc': '0.9085', 'eval_runtime': '61.66', 'eval_samples_per_second': '10.67', 'eval_steps_per_second': '2.676', 'epoch': '2'}
{'loss': '0.298', 'grad_norm': '3.137', 'learning_rate': '0.00015', 'epoch': '2.083'}
{'loss': '0.3196', 'grad_norm': '2.747', 'learning_rate': '0.00015', 'epoch': '2.257'}
{'loss': '0.2669', 'grad_norm': '4.484', 'learning_rate': '0.00015', 'epoch': '2.431'}
{'loss': '0.3854', 'grad_norm': '1.258', 'learning_rate': '0.00015', 'epoch': '2.605'}
{'loss': '0.2453', 'grad_norm': '1.452', 'learning_rate': '0.00015', 'epoch': '2.778'}
{'loss': '0.2743', 'grad_norm': '8.439', 'learning_rate': '0.00015', 'epoch': '2.952'}
{'eval_loss': '0.04422', 'eval_accuracy': '0.9073', 'eval_balanced_accuracy': '0.8632', 'eval_mcc': '0.7122', 'eval_precision': '0.9483', 'eval_recall': '0.9357', 'eval_f1': '0.942', 'eval_threshold': '0.65', 'eval_natix_reward': '0.6702', 'eval_tp': '495', 'eval_tn': '102', 'eval_fp': '27', 'eval_fn': '34', 'eval_auroc': '0.9469', 'eval_runtime': '58.59', 'eval_samples_per_second': '11.23', 'eval_steps_per_second': '2.816', 'epoch': '3'}
{'loss': '0.2202', 'grad_norm': '1.488', 'learning_rate': '0.00015', 'epoch': '3.125'}
{'loss': '0.2531', 'grad_norm': '6.7', 'learning_rate': '0.00015', 'epoch': '3.299'}
{'loss': '0.283', 'grad_norm': '6.648', 'learning_rate': '0.000146', 'epoch': '3.473'}
{'loss': '0.2903', 'grad_norm': '8.379', 'learning_rate': '9.922e-05', 'epoch': '3.646'}
{'loss': '0.2181', 'grad_norm': '1.822', 'learning_rate': '3.362e-05', 'epoch': '3.82'}
{'loss': '0.2239', 'grad_norm': '6.324', 'learning_rate': '1.5e-06', 'epoch': '3.994'}
{'eval_loss': '0.02593', 'eval_accuracy': '0.921', 'eval_balanced_accuracy': '0.8717', 'eval_mcc': '0.7479', 'eval_precision': '0.9492', 'eval_recall': '0.9527', 'eval_f1': '0.9509', 'eval_threshold': '0.43', 'eval_natix_reward': '0.7249', 'eval_tp': '504', 'eval_tn': '102', 'eval_fp': '27', 'eval_fn': '25', 'eval_auroc': '0.9546', 'eval_runtime': '59.43', 'eval_samples_per_second': '11.07', 'eval_steps_per_second': '2.776', 'epoch': '4'}
{'train_runtime': '3359', 'train_samples_per_second': '5.482', 'train_steps_per_second': '0.171', 'train_loss': '0.2858', 'epoch': '4'}
100%|██████████| 576/576 [55:59<00:00,  5.83s/it]
100%|██████████| 165/165 [00:57<00:00,  2.87it/s]
100%|██████████| 165/165 [00:59<00:00,  2.76it/s]
Using cache found in /home/ubuntu/roadwork_storage/cache/torch/hub/NVlabs_RADIO_main
Loading weights: 100%|██████████| 1096/1096 [00:00<00:00, 4480.57it/s]



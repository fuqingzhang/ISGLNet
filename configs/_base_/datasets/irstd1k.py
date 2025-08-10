# dataset settings
data = dict(
    dataset_type='IRSTD-1k',
    data_root='./datasets/IRSTD-1k',
    base_size=512,
    crop_size=512,
    data_aug=True,
    suffix='png',
    num_workers=8,
    train_batch=10,
    test_batch=10,
    train_dir='trainval',
    test_dir='test'
)

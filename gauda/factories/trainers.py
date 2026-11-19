from gauda.trainers.ldm import JointLDMTrainer
from gauda.trainers.phiseg import PHiSegTrainer
from gauda.trainers.vqgan import ImageVQGANTrainer, MaskVQGANTrainer


def build_trainer(config, data, output_dir, devices):
    trainers = {
        "image_vqgan": ImageVQGANTrainer,
        "mask_vqgan": MaskVQGANTrainer,
        "joint_ldm": JointLDMTrainer,
        "phiseg": PHiSegTrainer,
    }
    name = config["trainer"]
    if name not in trainers:
        raise ValueError(f"Unsupported trainer '{name}'")
    return trainers[name](config, data, output_dir, devices)

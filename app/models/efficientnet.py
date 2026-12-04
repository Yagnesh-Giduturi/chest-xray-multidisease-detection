from app.models.factory import build_model

def create(num_classes: int, pretrained: bool = False):
    return build_model("efficientnet_b0", num_classes, pretrained)

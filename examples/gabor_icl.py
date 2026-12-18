"""Suivre un exemple dans Perceiver.forward, sur CPU et sans checkpoint."""

import torch

from tsicl import TSICL, Perceiver, PerceiverConfig


def main():
    torch.manual_seed(42)
    cfg = PerceiverConfig(d_model=32, nhead=4, d_ff=64, num_latents=12, num_latent_layers=1)
    model = Perceiver(cfg).eval()
    pipe = TSICL.from_model(model, device="cpu")

    # Six pas observables puis deux pas à prédire. La dernière cible manque.
    nan = torch.nan
    history = torch.tensor([12, 14, 11, 16, 15, nan]).view(1, 6, 1)
    labels = torch.tensor([17.0, 18.0]).view(1, 2, 1)
    covariates = torch.tensor([
        [8, 7, 9, 8, 10, 9, nan, nan],  # température mesurée
        [0, 0, 0, 1, 0, 0, 1, 0],      # calendrier des promotions
    ]).view(1, 2, 8, 1)

    # Entrer dans Perceiver.forward avec le débogueur sur cet appel.
    pred, target = pipe.forward_train(history, labels, covariates)
    print("Quantiles transformés", tuple(pred.shape))
    print("Cible transformée", tuple(target.shape))

    # Les observations futures servent au calcul de la perte uniquement.
    other_pred, other_target = pipe.forward_train(history, labels + 100, covariates)
    torch.testing.assert_close(pred, other_pred, rtol=0, atol=0)
    assert not torch.equal(target, other_target)
    print("Changer les deux valeurs à prédire laisse les prévisions inchangées.")

    # Un scénario de promotion différent est une information disponible à la prévision.
    scenario = covariates.clone()
    scenario[0, 1, 6, 0] = 0
    alternative, _ = pipe.forward_train(history, labels, scenario)
    median = cfg.nb_quantiles // 2
    change = alternative[0, :, median] - pred[0, :, median]
    print("Écart de médiane transformée sans promotion", change.detach().tolist())
    print("Poids aléatoires. Le signe et la taille de cet écart ne sont pas interprétables.")


if __name__ == "__main__":
    main()

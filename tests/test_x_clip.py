import copy
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from x_clip import (
    CLIP,
    CLIPTrainer,
    TextTransformer,
    VisionTransformer,
    ModalityTower,
    Losses,
    RotationScale,
    AdaptiveAlignmentLRScheduler,
    DISTANCE_FNS,
    register_distance,
    hyperboloid_expmap_0,
    hyperboloid_geodesic_dist,
    hyperboloid_minkowski_inner
)
from x_clip.x_clip import spectral_contrastive_loss

# fixtures

@pytest.fixture(autouse = True)
def set_seed():
    torch.manual_seed(0)

def make_clip(dim_latent = 16, **kwargs):
    return CLIP(
        dim_text = 32,
        dim_image = 32,
        dim_latent = dim_latent,
        num_text_tokens = 100,
        text_enc_depth = 1,
        text_seq_len = 8,
        text_heads = 2,
        visual_enc_depth = 1,
        visual_image_size = 8,
        visual_patch_size = 4,
        visual_heads = 2,
        visual_patch_dropout = 0.1,
        **kwargs
    )

def make_data(batch = 4):
    text = torch.randint(0, 100, (batch, 8))
    images = torch.randn(batch, 3, 8, 8)
    return text, images

class AudioEncoder(nn.Module):
    def __init__(self, dim = 32, input_dim = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )

    def forward(self, audio):
        return self.net(audio)

def make_trilinear_data(batch = 4):
    text = torch.randint(0, 100, (batch, 8))
    video = torch.randn(batch, 2, 3, 8, 8)
    audio = torch.randn(batch, 16)
    return text, video, audio

def make_extra_modality(dim = 32, input_dim = 16):
    return {
        'encoder': AudioEncoder(dim = dim, input_dim = input_dim),
        'dim': dim,
        'pool': 'none'
    }

def make_trilinear_clip(**kwargs):
    return make_clip(
        extra_modalities = {'audio': make_extra_modality()},
        **kwargs
    )

def make_quadmodal_clip(**kwargs):
    return make_clip(
        extra_modalities = {
            'audio': make_extra_modality(),
            'depth': make_extra_modality()
        },
        **kwargs
    )

# e2e tests

@pytest.mark.parametrize('spectral_loss_weight', (0., 0.1))
@pytest.mark.parametrize('asymmetric_infonce', (False, True))
@pytest.mark.parametrize('logsumexp_reg_loss_weight', (0., 0.01))
@pytest.mark.parametrize('negative_mse_loss_weight', (0., 0.1))
def test_x_clip_e2e(
    spectral_loss_weight,
    asymmetric_infonce,
    logsumexp_reg_loss_weight,
    negative_mse_loss_weight
):
    if logsumexp_reg_loss_weight > 0. and not asymmetric_infonce:
        pytest.skip('logsumexp regularizer requires asymmetric infonce')

    clip = make_clip(
        spectral_loss_weight = spectral_loss_weight,
        asymmetric_infonce = asymmetric_infonce,
        logsumexp_reg_loss_weight = logsumexp_reg_loss_weight,
        negative_mse_loss_weight = negative_mse_loss_weight
    )

    text, images = make_data()
    loss = clip(text, images, return_loss = True)

    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in clip.parameters())

@pytest.mark.parametrize('extra_latent_projection', (False, True))
@pytest.mark.parametrize('decoupled_contrastive_learning', (False, True))
def test_x_clip_e2e_projection_and_dcl(extra_latent_projection, decoupled_contrastive_learning):
    clip = make_clip(
        extra_latent_projection = extra_latent_projection,
        decoupled_contrastive_learning = decoupled_contrastive_learning,
        spectral_loss_weight = 0.1,
        asymmetric_infonce = True,
        logsumexp_reg_loss_weight = 0.01,
        negative_mse_loss_weight = 0.1
    )

    text, images = make_data()
    loss = clip(text, images, return_loss = True)

    assert torch.isfinite(loss)
    loss.backward()

@pytest.mark.parametrize('aug_text', (False, True))
@pytest.mark.parametrize('aug_image', (False, True))
def test_x_clip_multiview_e2e(aug_text, aug_image):
    clip = make_clip(
        extra_latent_projection = True,
        multiview_loss_weight = 0.1,
        spectral_loss_weight = 0.1,
        asymmetric_infonce = True,
        logsumexp_reg_loss_weight = 0.01,
        negative_mse_loss_weight = 0.1
    )

    text, images = make_data()
    aug_text = torch.randint(0, 100, (4, 8)) if aug_text else None
    aug_image = torch.randn(4, 3, 8, 8) if aug_image else None

    loss = clip(text, images, aug_text = aug_text, aug_image = aug_image, return_loss = True)

    assert torch.isfinite(loss)
    loss.backward()

def test_x_clip_trilinear_text_video_audio():
    clip = make_trilinear_clip(
        extra_latent_projection = True,
        spectral_loss_weight = 0.1,
        asymmetric_infonce = True,
        logsumexp_reg_loss_weight = 0.01,
        negative_mse_loss_weight = 0.1
    )

    text, video, audio = make_trilinear_data()
    loss = clip(text, video, modalities = {'audio': audio}, return_loss = True)

    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in clip.parameters())
    assert clip.modalities['audio'].to_latent.weight.grad is not None

def test_x_clip_trilinear_inference():
    clip = make_trilinear_clip(extra_latent_projection = True)
    clip.eval()

    text, video, audio = make_trilinear_data()

    with torch.no_grad():
        sims = clip(text, video, modalities = {'audio': audio})

    assert set(sims.keys()) == {('text', 'image'), ('text', 'audio'), ('image', 'audio')}
    assert all(sim.shape == (4,) for sim in sims.values())

def test_x_clip_trilinear_return_latents():
    clip = make_trilinear_clip(extra_latent_projection = True)
    clip.eval()

    text, video, audio = make_trilinear_data()

    with torch.no_grad():
        base_latents, extra_latents = clip(text, video, modalities = {'audio': audio}, return_latents = True)

    expected = {'text', 'image', 'audio'}
    assert set(base_latents.keys()) == expected
    assert set(extra_latents.keys()) == expected
    assert all(latent.shape == (4, 16) for latent in base_latents.values())
    assert all(latent.shape == (4, 16) for latent in extra_latents.values())

def test_x_clip_trilinear_fine_grained():
    clip = make_trilinear_clip(
        use_all_token_embeds = True,
        extra_latent_projection = True,
        asymmetric_infonce = True,
        logsumexp_reg_loss_weight = 0.01,
        negative_mse_loss_weight = 0.1
    )

    text, video, audio = make_trilinear_data()
    loss = clip(text, video, modalities = {'audio': audio}, return_loss = True)

    assert torch.isfinite(loss)
    loss.backward()

def test_x_clip_quadmodal_text_video_audio_depth():
    clip = make_quadmodal_clip(
        extra_latent_projection = True,
        spectral_loss_weight = 0.1,
        asymmetric_infonce = True,
        logsumexp_reg_loss_weight = 0.01,
        negative_mse_loss_weight = 0.1
    )

    text, video, audio = make_trilinear_data()
    depth = torch.randn(4, 16)

    loss = clip(
        text,
        video,
        modalities = {'audio': audio, 'depth': depth},
        return_loss = True
    )

    assert torch.isfinite(loss)
    loss.backward()
    assert clip.modalities['audio'].to_latent.weight.grad is not None
    assert clip.modalities['depth'].to_latent.weight.grad is not None

def test_x_clip_fully_custom_modalities():
    caption_encoder = TextTransformer(
        dim = 32,
        num_tokens = 100,
        max_seq_len = 8,
        depth = 1,
        heads = 2,
        dim_head = 64
    )

    video_encoder = VisionTransformer(
        dim = 32,
        image_size = 8,
        patch_size = 4,
        channels = 3,
        depth = 1,
        heads = 2,
        dim_head = 64,
        patch_dropout = 0.1
    )

    clip = CLIP(
        modalities = {
            'caption': ModalityTower(
                caption_encoder,
                dim = 32,
                dim_latent = 16,
                pool = 'cls',
                has_cls_token = True,
                mask_fn = lambda x: x != 0,
                pass_mask = True
            ),
            'video': ModalityTower(
                video_encoder,
                dim = 32,
                dim_latent = 16,
                pool = 'cls',
                has_cls_token = True
            ),
            'audio': ModalityTower(
                AudioEncoder(dim = 32),
                dim = 32,
                dim_latent = 16,
                pool = 'none'
            ),
            'depth': ModalityTower(
                AudioEncoder(dim = 32),
                dim = 32,
                dim_latent = 16,
                pool = 'none'
            )
        },
        dim_latent = 16,
        extra_latent_projection = True,
        spectral_loss_weight = 0.1,
        asymmetric_infonce = True,
        logsumexp_reg_loss_weight = 0.01,
        negative_mse_loss_weight = 0.1
    )

    text, video, audio = make_trilinear_data()
    depth = torch.randn(4, 16)

    loss = clip(
        modalities = {
            'caption': text,
            'video': video,
            'audio': audio,
            'depth': depth
        },
        return_loss = True
    )

    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in clip.parameters())

def test_x_clip_fine_grained_e2e():
    clip = make_clip(
        use_all_token_embeds = True,
        extra_latent_projection = True,
        asymmetric_infonce = True,
        logsumexp_reg_loss_weight = 0.01,
        negative_mse_loss_weight = 0.1
    )

    text, images = make_data()
    loss = clip(text, images, return_loss = True)

    assert torch.isfinite(loss)
    loss.backward()

@pytest.mark.parametrize('text_causal_mask', (False, True))
def test_x_clip_text_rotary_pos_emb(text_causal_mask):
    clip = make_clip(
        text_rotary_pos_emb = True,
        text_causal_mask = text_causal_mask,
        text_eos_id = 1 if text_causal_mask else None
    )

    text, images = make_data()
    text[:, -1] = 1

    loss = clip(text, images, return_loss = True)

    assert torch.isfinite(loss)
    loss.backward()

def test_spectral_contrastive_learning_rejects_fine_grained():
    with pytest.raises(AssertionError):
        make_clip(use_all_token_embeds = True, spectral_loss_weight = 0.1)

def test_logsumexp_regularizer_requires_asymmetric_infonce():
    with pytest.raises(AssertionError):
        make_clip(logsumexp_reg_loss_weight = 0.01)

# loss breakdown

def test_x_clip_loss_breakdown():
    clip = make_clip(
        spectral_loss_weight = 0.1,
        asymmetric_infonce = True,
        logsumexp_reg_loss_weight = 0.01,
        negative_mse_loss_weight = 0.1
    )

    text, images = make_data()
    losses = clip(text, images, return_loss = True, return_loss_breakdown = True)

    assert isinstance(losses, Losses)
    assert losses._fields == Losses._fields

    expected = losses.contrastive \
        + losses.spectral * 0.1 \
        + losses.logsumexp * 0.01 \
        + losses.negative_mse * 0.1

    assert torch.allclose(losses.loss, expected)

def test_x_clip_loss_breakdown_requires_loss():
    clip = make_clip()
    text, images = make_data()

    with pytest.raises(AssertionError):
        clip(text, images, return_loss = False, return_loss_breakdown = True)

# loss formula

def test_spectral_contrastive_loss_formula():
    text_latents = F.normalize(torch.randn(2, 4, 8), dim = -1)
    image_latents = F.normalize(torch.randn(2, 4, 8), dim = -1)

    loss = spectral_contrastive_loss(text_latents, image_latents)

    sim = torch.einsum('m i d, n j d -> m n i j', text_latents, image_latents)
    pos = torch.diagonal(sim, dim1 = -2, dim2 = -1).mean()

    neg_mask = ~torch.eye(4, dtype = torch.bool)
    neg = sim[..., neg_mask]

    expected = -2 * pos + (neg ** 2).mean()
    assert torch.allclose(loss, expected)

# plato's key (RotationScale)

@pytest.mark.parametrize('dim_in,dim_out', [(16, 16), (32, 16), (16, 32)])
@pytest.mark.parametrize('learnable_bias', (False, True))
def test_rotation_scale(dim_in, dim_out, learnable_bias):
    layer = RotationScale(dim_in, dim_out, learnable_bias = learnable_bias)
    x = torch.randn(8, dim_in)

    if dim_in == dim_out:
        assert torch.allclose(layer(x), x, atol = 1e-5)

    with torch.no_grad():
        layer.weight.copy_(torch.randn(dim_out, dim_in))
        if learnable_bias:
            layer.out_shift.copy_(torch.randn(dim_out) * 0.1)

    q = layer.orthogonal_weight
    gram = q @ q.T if dim_out <= dim_in else q.T @ q
    assert torch.allclose(gram, torch.eye(min(dim_in, dim_out)), atol = 1e-4)

    out = layer(x)
    assert out.shape == (8, dim_out)
    out.pow(2).sum().backward()
    assert all(p.grad is not None for p in layer.parameters())

    assert torch.allclose(copy.deepcopy(layer)(x), out)

@pytest.mark.parametrize('dim_in,dim_out,det', [(24, 24, +1), (24, 24, -1), (16, 32, None), (32, 16, None)])
def test_rotation_scale_fit_procrustes(dim_in, dim_out, det):
    u, _, vh = torch.linalg.svd(torch.randn(dim_out, dim_in), full_matrices = False)
    rot_true = u @ vh
    if det is not None and torch.linalg.det(rot_true) * det < 0:
        rot_true[:, 0] *= -1

    scale_true = 2.0
    is_square = dim_in == dim_out
    mu_in = torch.randn(dim_in) if is_square else 0.
    mu_out = torch.randn(dim_out) if is_square else 0.

    source = torch.linalg.qr(torch.randn(128, dim_in))[0] if dim_in > dim_out else torch.randn(128, dim_in) + mu_in
    target = mu_out + scale_true * ((source - mu_in) @ rot_true.T)

    layer = RotationScale(dim_in, dim_out, learnable_bias = is_square).fit_procrustes(source, target).eval()
    assert torch.allclose(layer(source), target, atol = 1e-4)
    assert torch.allclose(layer.scale, torch.tensor(scale_true), atol = 1e-4)

@pytest.mark.parametrize('extra_latent_projection', (False, True))
@pytest.mark.parametrize('use_all_token_embeds', (False, True))
def test_clip_rotation_scale(extra_latent_projection, use_all_token_embeds):
    clip = make_clip(
        dim_latent = 32,
        rotation_scale_anchor = 'image',
        extra_latent_projection = extra_latent_projection,
        use_all_token_embeds = use_all_token_embeds
    )

    assert isinstance(clip.modalities['text'].to_latent, RotationScale)
    assert isinstance(clip.modalities['image'].to_latent, nn.Identity)
    assert clip.rotation_scale_modalities == ('text',)

    text, images = make_data()
    loss = clip(text, images, freeze_image_encoder = True, return_loss = True)
    assert torch.isfinite(loss)
    loss.backward()

    assert clip.modalities['text'].rotation_scale.weight.grad is not None
    assert all(p.grad is None for p in clip.modalities['image'].encoder.parameters())

    clip.eval()
    with torch.no_grad():
        lat_t, lat_i = clip(text, images, return_latents = True)[:2]
        assert torch.allclose(lat_t.norm(dim = -1), torch.ones_like(lat_t[..., 0]), atol = 1e-5)
        assert torch.allclose(lat_i.norm(dim = -1), torch.ones_like(lat_i[..., 0]), atol = 1e-5)

def test_clip_rotation_scale_per_modality():
    # subset string, all=True, dict toggle, and N-modality per-encoder kwargs
    clip_sub = make_clip(dim_latent = 32, use_rotation_scale = 'text')
    assert clip_sub.rotation_scale_modalities == ('text',)
    assert isinstance(clip_sub.modalities['image'].to_latent, nn.Identity)

    clip_all = make_clip(dim_latent = 32, use_rotation_scale = True)
    assert set(clip_all.rotation_scale_modalities) == {'text', 'image'}

    clip_dict = make_clip(dim_latent = 32, use_rotation_scale = {'text': True, 'image': False})
    assert clip_dict.rotation_scale_modalities == ('text',)
    clip_dict.fit_procrustes(*make_data())

    clip_tri = make_trilinear_clip(
        dim_latent = 32,
        use_rotation_scale = {'text': {'learnable_bias': False}, 'audio': True, 'image': False}
    )
    assert clip_tri.modalities['text'].rotation_scale.in_shift is None
    assert clip_tri.modalities['audio'].rotation_scale.in_shift is not None
    assert isinstance(clip_tri.modalities['image'].to_latent, nn.Identity)

    text, video, audio = make_trilinear_data()
    loss = clip_tri(text, video, modalities = {'audio': audio}, return_loss = True)
    assert torch.isfinite(loss)
    loss.backward()
    assert clip_tri.modalities['text'].rotation_scale.weight.grad is not None
    assert clip_tri.modalities['audio'].rotation_scale.weight.grad is not None

def test_clip_fit_procrustes_and_frozen_view():
    dim = 32
    u, _, vh = torch.linalg.svd(torch.randn(dim, dim))
    rot, shift = u @ vh, torch.randn(dim)

    class ViewEncoder(nn.Module):
        def __init__(self, w, b):
            super().__init__()
            self.proj = nn.Linear(dim, dim, bias = False)
            with torch.no_grad():
                self.proj.weight.copy_(w)
            self.register_buffer('shift', b)

        def forward(self, x):
            return (self.proj(x) + self.shift).unsqueeze(1)[:, 0]

    clip = CLIP(
        modalities = {
            'a': ModalityTower(ViewEncoder(rot, shift), dim = dim, dim_latent = dim, pool = 'none'),
            'b': ModalityTower(ViewEncoder(torch.eye(dim), torch.zeros(dim)), dim = dim, dim_latent = dim, pool = 'none')
        },
        dim_latent = dim,
        rotation_scale_anchor = 'b'
    )

    x = torch.randn(128, dim)
    clip.fit_procrustes(modalities = {'a': x, 'b': x})

    loss = clip(modalities = {'a': x[:8], 'b': x[:8]}, freeze_encoders = {'b': True}, return_loss = True)
    assert torch.isfinite(loss)
    loss.backward()

    clip.eval()
    with torch.no_grad():
        lat_a, lat_b = clip(modalities = {'a': x, 'b': x}, return_latents = True)
    assert F.cosine_similarity(lat_a, lat_b, dim = -1).mean() > 0.999

def test_parameter_groups_and_adaptive_lr():
    clip = make_clip(dim_latent = 32, rotation_scale_anchor = 'image')
    groups = clip.parameter_groups(alignment_lr = 3e-2, encoder_lr = 1e-5, other_lr = 1e-3)
    by_name = {g['name']: g for g in groups}

    assert set(by_name) == {'alignment', 'encoders', 'other'}
    assert by_name['alignment']['lr'] == 3e-2 and by_name['encoders']['lr'] == 1e-5

    anchor_ids = {id(p) for p in clip.modalities['image'].encoder.parameters()}
    assert anchor_ids.isdisjoint({id(p) for g in groups for p in g['params']})

    # alignable -> encoder lr stays at floor
    opt = torch.optim.AdamW(clip.parameter_groups(alignment_lr = 3e-2, encoder_lr = 1e-5))
    sched = AdaptiveAlignmentLRScheduler(opt, min_encoder_lr = 1e-5, max_encoder_lr = 1e-3, loss_threshold = 0.5, warmup_steps = 5, patience = 5)
    for step in range(40):
        sched.step(3.0 * (0.85 ** step))
    assert not sched.unaligned_detected and sched.encoder_lr == 1e-5

    # plateau above threshold -> encoder lr ramps to max
    opt2 = torch.optim.AdamW(clip.parameter_groups(alignment_lr = 3e-2, encoder_lr = 0.))
    sched2 = AdaptiveAlignmentLRScheduler(opt2, min_encoder_lr = 0., max_encoder_lr = 1e-3, loss_threshold = 0.5, warmup_steps = 5, patience = 5, growth_factor = 2.0)
    for _ in range(40):
        sched2.step(2.5)
    assert sched2.unaligned_detected and sched2.encoder_lr == 1e-3

# accelerate trainer

class MockPairedDataset(torch.utils.data.Dataset):
    def __init__(self, length = 16, as_dict = False):
        self.length = length
        self.as_dict = as_dict

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        text, image = torch.randint(0, 100, (8,)), torch.randn(3, 8, 8)
        return {'text': text, 'image': image} if self.as_dict else (text, image)

def test_trainer_standard(tmp_path):
    trainer = CLIPTrainer(
        make_clip(),
        dataset = MockPairedDataset(16),
        valid_dataset = MockPairedDataset(8),
        num_train_steps = 4,
        batch_size = 4,
        learning_rate = 1e-3,
        warmup_steps = 2,
        eval_every = 2,
        checkpoint_every = 4,
        checkpoint_folder = str(tmp_path),
        cpu = True
    )

    assert not trainer.has_plato_rotation and trainer.adaptive_scheduler is None
    assert set(trainer.current_lrs()) == {'all'}
    assert pytest.approx(trainer.current_lrs()['all']) == 5e-4

    trainer()
    ckpt = tmp_path / 'clip.4.pt'
    assert int(trainer.step.item()) == 4 and ckpt.exists()
    trainer.load(ckpt)
    assert int(trainer.step.item()) == 4

@pytest.mark.parametrize('use_anchor', (False, True))
def test_trainer_plato_adaptive(use_anchor, tmp_path):
    clip_kwargs = dict(rotation_scale_anchor = 'image') if use_anchor else dict(use_rotation_scale = True)
    trainer = CLIPTrainer(
        make_clip(dim_latent = 32, **clip_kwargs),
        dataset = MockPairedDataset(16, as_dict = True),
        valid_dataset = MockPairedDataset(8, as_dict = True),
        num_train_steps = 12,
        batch_size = 4,
        grad_accum_every = 2,
        learning_rate = 1e-3,
        plato_learning_rate = 2e-2,
        encoder_learning_rate = 1e-5,
        max_encoder_learning_rate = 5e-4,
        plato_warmup_steps = 4,
        warmup_steps = 6,
        adaptive_lr_kwargs = dict(loss_threshold = 0.01, warmup_steps = 2, patience = 2, growth_factor = 4.0),
        eval_every = 6,
        checkpoint_every = 12,
        checkpoint_folder = str(tmp_path),
        procrustes_init = use_anchor,
        cpu = True
    )

    assert trainer.has_plato_rotation and trainer.adaptive_scheduler is not None
    assert set(trainer.current_lrs()) == {'alignment', 'encoders', 'other'}
    assert pytest.approx(trainer.current_lrs()['alignment']) == 2e-2 / 4
    assert pytest.approx(trainer.current_lrs()['encoders']) == 1e-5
    if use_anchor:
        assert trainer.freeze_encoders.get('image') is True

    trainer()
    assert int(trainer.step.item()) == 12
    assert trainer.adaptive_scheduler.unaligned_detected and trainer.current_lrs()['encoders'] > 1e-5

    saved_lr = trainer.adaptive_scheduler.encoder_lr
    trainer.adaptive_scheduler._set_encoder_lr(1e-5)
    trainer.load(tmp_path / 'clip.12.pt')
    assert pytest.approx(trainer.adaptive_scheduler.encoder_lr) == saved_lr

def test_trainer_plato_delayed_ramp_and_hyperbolic():
    clip = make_clip(dim_latent = 32, distance_fn = 'hyperbolic', hyperbolic_depth = 1, use_rotation_scale = True)
    trainer = CLIPTrainer(
        clip,
        dataset = MockPairedDataset(16),
        valid_dataset = MockPairedDataset(8),
        num_train_steps = 10,
        batch_size = 4,
        plato_learning_rate = 1e-2,
        encoder_learning_rate = 1e-5,
        max_encoder_learning_rate = 1e-3,
        plato_warmup_steps = 2,
        adaptive_encoder_lr = False,
        encoder_delay_steps = 4,
        encoder_ramp_steps = 4,
        eval_every = 10,
        cpu = True
    )

    assert trainer.has_plato_rotation and trainer.adaptive_scheduler is None
    data_iter = iter(trainer.dataloader)
    for _ in range(3):
        trainer.train_step(data_iter)
    assert pytest.approx(trainer.current_lrs()['encoders']) == 1e-5

    trainer()
    assert int(trainer.step.item()) == 10 and trainer.current_lrs()['encoders'] > 1e-5

# distances & hyperbolic geodesic

def test_hyperboloid_geodesic():
    c = 0.5
    hx = hyperboloid_expmap_0(torch.randn(6, 16) * 0.5, curvature = c)
    hy = hyperboloid_expmap_0(torch.randn(6, 16) * 0.5, curvature = c)
    assert hx.shape == (6, 17)

    mink_self = hyperboloid_minkowski_inner(hx, hx)
    assert torch.allclose(mink_self, torch.full_like(mink_self, -1. / c), atol = 1e-4)

    d_self = hyperboloid_geodesic_dist(hx, hx, curvature = c, smoothened = False)
    assert torch.allclose(d_self, torch.zeros_like(d_self), atol = 1e-5)

    d_pair = hyperboloid_geodesic_dist(hx, hy, curvature = c)
    d_all = hyperboloid_geodesic_dist(hx, hy, curvature = c, all_pairs = True)
    assert d_all.shape == (6, 6) and (d_all >= 0.).all()
    assert torch.allclose(d_all.diagonal(), d_pair, atol = 1e-5)
    assert torch.allclose(d_all, hyperboloid_geodesic_dist(hy, hx, curvature = c, all_pairs = True).T, atol = 1e-5)

@pytest.mark.parametrize('distance_name', (
    'cosine', 'dot', 'euclidean', 'squared_euclidean',
    'chord', 'squared_chord', 'hyperbolic', 'hyperbolic_minkowski',
))
def test_clip_builtin_distances(distance_name):
    clip = make_clip(distance_fn = distance_name)
    text, images = make_data()

    loss = clip(text, images, return_loss = True)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in clip.parameters())

    clip.eval()
    with torch.no_grad():
        sim = clip(text, images)
        lat_t, lat_i = clip(text, images, return_latents = True)

    expected_dim = 17 if distance_name in ('hyperbolic', 'hyperbolic_minkowski') else 16
    assert sim.shape == (4,) and torch.isfinite(sim).all()
    assert lat_t.shape == (4, expected_dim) and lat_i.shape == (4, expected_dim)

@pytest.mark.parametrize('hyperbolic_depth', (0, 2))
@pytest.mark.parametrize('extra_latent_projection', (False, True))
def test_clip_hyperbolic_and_fine_grained(hyperbolic_depth, extra_latent_projection):
    with pytest.raises(AssertionError):
        make_clip(distance_fn = 'hyperbolic', l2norm_latents = True)

    text, images = make_data()
    clip = make_clip(
        dim_latent = 32,
        distance_fn = 'hyperbolic',
        hyperbolic_depth = hyperbolic_depth,
        extra_latent_projection = extra_latent_projection,
        use_rotation_scale = True,
        sim_reg_loss_weight = 0.1
    )

    loss = clip(text, images, return_loss = True)
    assert torch.isfinite(loss)
    loss.backward()
    assert clip.modalities['text'].rotation_scale.weight.grad is not None
    if hyperbolic_depth > 0:
        assert all(p.grad is not None for p in clip.hyperboloid_heads.parameters())

    clip_fg = make_clip(distance_fn = 'hyperbolic', hyperbolic_depth = hyperbolic_depth, use_all_token_embeds = True)
    loss_fg = clip_fg(text, images, return_loss = True)
    assert torch.isfinite(loss_fg)
    loss_fg.backward()

def test_clip_custom_distance_and_registry():
    def l1_dist(x, y, *, all_pairs = False):
        diff = (x[..., :, None, :] - y[..., None, :, :]) if all_pairs else (x - y)
        return diff.abs().sum(dim = -1)

    def rbf_sim(x, y, *, all_pairs = False):
        diff = (x[..., :, None, :] - y[..., None, :, :]) if all_pairs else (x - y)
        return (-0.1 * diff.square().sum(dim = -1)).exp()

    text, images = make_data()

    clip = make_clip(distance_fn = l1_dist)
    loss = clip(text, images, return_loss = True)
    assert torch.isfinite(loss)
    loss.backward()

    clip.eval()
    with torch.no_grad():
        lat_t, lat_i = clip(text, images, return_latents = True)
        assert torch.allclose(clip.calc_similarity(lat_t, lat_i), -clip.calc_distance(lat_t, lat_i))

    clip_sim = make_clip(similarity_fn = rbf_sim)
    loss_sim = clip_sim(text, images, return_loss = True)
    assert torch.isfinite(loss_sim)
    loss_sim.backward()

    try:
        register_distance('_test_l1', l1_dist)
        loss_reg = make_clip(distance_fn = '_test_l1')(text, images, return_loss = True)
        assert torch.isfinite(loss_reg)
        loss_reg.backward()
    finally:
        DISTANCE_FNS.pop('_test_l1', None)

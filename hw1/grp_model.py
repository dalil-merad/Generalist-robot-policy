import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


def get_patches_fast(images, cfg):
    from einops import rearrange
    batch_size, height, width, channels = images.shape
    patch_size = cfg.patch_size ## n_patches = 8

    patches = rearrange(images[:,:,:,:3], 'b (h p1) (w p2) c -> b (h w) (p1 p2 c)', p1 = patch_size, p2 = patch_size)
    if channels > 3:
        ## History stacking in the channel dimension for observations only, not goal images.
        patches = rearrange(images, 'b (h p1) (w p2) (c hs) -> b (h w hs) (p1 p2 c)', p1 = patch_size, p2 = patch_size, hs=cfg.policy.obs_stacking) ## Stack the history in the channel dimension
    return patches


def calc_positional_embeddings(sequence_length, d):
    result = torch.ones(sequence_length, d)
    for i in range(sequence_length):
        for j in range(d):
            result[i][j] = np.sin(i / (10000 ** (j / d))) if j % 2 == 0 else np.cos(i / (10000 ** ((j - 1) / d)))
    return result


class Head(nn.Module):
    """ one head of self-attention """

    def __init__(self, head_size, n_embd, dropout):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.head_size = head_size  # Store for scaling


    def forward(self, x: Tensor, mask=None|torch.Tensor):
        B,T,C = x.shape  # C = n_embd
        # TODO DONE: 
        ## Provide the block masking logic for the attention head
        k = self.key(x)  
        q = self.query(x)  
        wei = q @ k.transpose(-2,-1) * self.head_size**-0.5  # Scale by head_size not C??
        
        if mask is None:
            mask = torch.ones(B, T, T, device=x.device)
        else:
            mask = mask.to(device=x.device)
            
        wei = wei.masked_fill(mask == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1) #softmax along the columns (sum of each row is 1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size, n_embd, dropout):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size, n_embd=n_embd, dropout=dropout) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        with torch.profiler.record_function("Self-Attention"):
            out = torch.cat([h(x, mask) for h in self.heads], dim=-1) # out shape: (B, T, num_heads * head_size) = (B, T, n_embd)
            out = self.dropout(self.proj(out))
        return out


class FeedFoward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, dropout):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size, n_embd=n_embd, dropout=dropout)
        self.ffwd = FeedFoward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x, mask=None):
        x = x + self.sa(self.ln1(x), mask)
        x = x + self.ffwd(self.ln2(x))
        return x


class GRP(nn.Module):
    def __init__(self, cfg, mlp_ratio=4):
        super(GRP, self).__init__()
        self._cfg = cfg
        chars = cfg.dataset.chars_list
        cfg.vocab_size = len(chars)
        # TODO DONE:
        
        ## Provide the logic for the GRP network
        if not self._cfg.dataset.encode_with_t5:
            self.token_embedding_table = nn.Embedding(cfg.vocab_size, cfg.n_embd)

        # Linear layer to project the patches of shape (BATCH_SIZE, n_obs_history*n_patches*n_patches, SEQ_LEN) to (BATCH_SIZE, SEQ_LEN, n_embd)
        # For example a 64x64 image with patch size 8 would have 64 patches/tokens per image or 64*obs_stacking tokens for the history stacked case,
        #  each token would be a vector of size 8*8*3 = 192 which needs to be projected to n_embd dimension.
        patch_dim = cfg.patch_size * cfg.patch_size * 3
        self.obs_patch_projection = nn.Linear(patch_dim, cfg.n_embd)
        self.goal_patch_projection = nn.Linear(patch_dim, cfg.n_embd)

        # 4) Transformer encoder blocks
        self.blocks = nn.Sequential(*[Block(cfg.n_embd, cfg.n_head, cfg.dropout) for _ in range(cfg.n_blocks)])
        
        # 5) Classification MLP head to produce action predictions from the output of the transformer blocks.
        if self._cfg.policy.discrete_actions.enabled:
            # One distribution over bins per action component and timestep.
            self.classifier = nn.Linear(
                cfg.n_embd, cfg.action_dim * cfg.policy.action_stacking * cfg.policy.discrete_actions.num_bins
            )
            self.loss = nn.CrossEntropyLoss(ignore_index=-100)  # Use cross-entropy loss for discrete actions
        else:
            self.classifier = nn.Linear(
                cfg.n_embd, cfg.action_dim * cfg.policy.action_stacking
            )  
            self.loss = nn.MSELoss(reduction='none')  # Use MSE loss for continuous actions

        self.cls_token = nn.Parameter(torch.randn(1, 1, cfg.n_embd))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, images, goals_txt, goal_imgs, targets=None, pose=None, mask_=False, last_action=None, target_mask=None):
        batch_size, height, width, channels = images.shape  # Channel-last, as in get_patches_fast.
        obs_patches = get_patches_fast(images, self._cfg)
        patches_g = get_patches_fast(goal_imgs, self._cfg)

        if self._cfg.dataset.encode_with_t5:
            goals_txt_embeddings = goals_txt
        else:
            goals_txt_embeddings = self.token_embedding_table(goals_txt)

        B, T, E = goals_txt_embeddings.shape

        # TODO: 
        ## Provide the logic to produce the output and loss for the GRP

        ######################################################
        # Map the vector corresponding to each patch to the hidden size dimension,
        ######################################################
        obs_embeddings = self.obs_patch_projection(obs_patches)  # Shape: (BATCH_SIZE, n_obs_history*n_patches*n_patches, n_embd)  
        goal_imgs_embeddings = self.goal_patch_projection(patches_g)  # Shape: (BATCH_SIZE, n_patches*n_patches, n_embd)

        ######################################################
        # Adding classification and goal_img tokens to the tokens
        ######################################################
        cls_token = self.cls_token.expand(B, 1, -1)
        inputs = torch.cat([cls_token, obs_embeddings, goal_imgs_embeddings, goals_txt_embeddings], dim=1)

        ######################################################
        # Adding positional embeddingcalc_positional_embeddings
        ######################################################
        pos_embeddings = calc_positional_embeddings(inputs.shape[1], self._cfg.n_embd).to(inputs.device)
        inputs += pos_embeddings

        ######################################################
        # Compute blocked masks
        # randomly blocking goals and/or text
        ######################################################  
        batch_size = inputs.shape[0]
        seq_len = inputs.shape[1]

        # First a mask of full 1's (Trues) of shape (BATCH_SIZE, SEQ_LEN, SEQ_LEN) and then we will set the appropriate tokens to 0 based on the attention masking logic.
        mask = torch.ones((batch_size, seq_len, seq_len), device=inputs.device, dtype=torch.bool)
        n_obs_tokens = obs_embeddings.shape[1]
        n_goal_img_tokens = goal_imgs_embeddings.shape[1]
        n_goal_txt_tokens = goals_txt_embeddings.shape[1]

        goal_img_start_idx = 1 + n_obs_tokens
        goal_img_end_idx = goal_img_start_idx + n_goal_img_tokens
        goal_txt_start_idx = goal_img_end_idx
        goal_txt_end_idx = goal_txt_start_idx + n_goal_txt_tokens

        if self.training and self._cfg.policy.random_masking_enabled:
            random = torch.rand((batch_size), device=inputs.device)

            # ~1/3 text-only -> hide goal image tokens
            hide_goal_img = random < 0.33

            # ~1/3 image-only -> hide text tokens
            hide_goal_txt = (random >= 0.33) & (random < 0.66)

            # Mask columns: no token can attend to the hidden modality
            mask[hide_goal_img, :, goal_img_start_idx:goal_img_end_idx] = False
            mask[hide_goal_txt, :, goal_txt_start_idx:goal_txt_end_idx] = False

        elif mask_:
            # In sim_eval.py the comment says mask_=True masks goal image.
            # This gives text-only conditioning at eval.
            mask[:, :, goal_img_start_idx:goal_img_end_idx] = False

        ######################################################
        # Transformer Blocks
        # We cannot call self.blocks(input) using the Sequential() because it does not pass out mask
        ######################################################
        out = inputs
        for block in self.blocks:
            out = block(out, mask=mask)

        ######################################################
        # Getting the classification token only
        ######################################################
        cls_token = out[:, 0, :]  # Shape: (BATCH_SIZE, n_embd)

        ######################################################
        # Compute output and loss
        ######################################################
        
        # Shape continuous: (BATCH_SIZE, action_dim * action_stacking)
        # Shape discrete: (BATCH_SIZE, action_dim * action_stacking * num_bins)
        logits = self.classifier(cls_token)  
        loss = None

        if targets is not None:
            if self._cfg.policy.discrete_actions.enabled:
                loss = self.loss(logits.reshape(-1, self._cfg.policy.discrete_actions.num_bins), targets.reshape(-1))  # Cross-entropy loss for discrete actions
            else:
                targets_mask_expanded = torch.repeat_interleave(target_mask, repeats=self._cfg.action_dim, dim=1).long()
                raw_loss = self.loss(logits, targets)  # MSE loss for continuous actions
                masked_loss = raw_loss * targets_mask_expanded  # Apply the mask to the loss
                loss = masked_loss.sum() / (targets_mask_expanded.sum() + 1e-8)  # Avoid division by zero

        return (logits, loss)
    
    def resize_image(self, image):
        """
        Docstring for resize_image
        
        :param self: Description
        :param image: Description
        self._resize_state = lambda sf:   cv2.resize(np.array(sf, dtype=np.float32), (cfg.image_shape[0], cfg.image_shape[1]))  # resize state
        """
        import cv2
        import numpy as _np
        img = _np.array(image, dtype=_np.float32)
        img = cv2.resize(img, (self._cfg.image_shape[0], self._cfg.image_shape[1]))
        return img

    def normalize_state(self, image):
        """
        Docstring for preprocess_state
        
        :param self: Description
        :param image: Description
        self._encode_state = lambda af:   ((af/(255.0)*2.0)-1.0) # encoder: take a float, output an integer
        self._resize_state = lambda sf:   cv2.resize(np.array(sf, dtype=np.float32), (cfg.image_shape[0], cfg.image_shape[1]))  # resize state
        """
        # img = _np.array(image, dtype=_np.float32)
        # img = cv2.resize(img, (self._cfg.image_shape[0], self._cfg.image_shape[1]))
        enc = ((image / 255.0) * 2.0) - 1.0
        # t = _torch.tensor(enc, dtype=_torch.float32, device=self._cfg.device)
        return enc
    
    def preprocess_state(self, image):
        img = self.resize_image(image)
        img = self.normalize_state(img)
        return img

    def preprocess_goal_image(self, image):
        return self.preprocess_state(image)
    
    def reset(self):
        """
        Reset the model's internal state if needed.
        """
        return None

    def encode_text_goal(self, goal, tokenizer=None, text_model=None):
        import numpy as _np
        import torch as _torch
        if self._cfg.dataset.encode_with_t5:
            if tokenizer is None or text_model is None:
                raise ValueError("tokenizer and text_model must be provided when using T5 encoding")
            # TODO:    
            ## Provide the logic converting text goal to T5 embedding tensor
            input_ids = tokenizer(goal, return_tensors="pt").input_ids.to(self._cfg.device)
            with torch.no_grad():
                goal_embedding = text_model.encoder(input_ids).last_hidden_state.detach()
                return goal_embedding  # Shape: (1, seq_len, n_embd)
        else:
            pad = " " * self._cfg.max_block_size
            goal_ = goal[:self._cfg.max_block_size] + pad[len(goal):self._cfg.max_block_size]
            try:
                stoi = {c: i for i, c in enumerate(self._cfg.dataset.chars_list)}
                ids = [stoi.get(c, 0) for c in goal_]
            except Exception:
                ids = [0] * self._cfg.max_block_size
            return _torch.tensor(_np.expand_dims(_np.array(ids, dtype=_np.int64), axis=0), dtype=_torch.long, device=self._cfg.device)

    def process_text_embedding_for_buffer(self, goal, tokenizer=None, text_model=None):
        """
        Process text goal embedding for storing in the circular buffer.
        Returns a numpy array of shape (max_block_size, n_embd) without batch dimension.
        """
        import numpy as _np
        if tokenizer is None or text_model is None:
            raise ValueError("tokenizer and text_model must be provided when using T5 encoding")
        
        goal_ = _np.zeros((self._cfg.max_block_size, self._cfg.n_embd), dtype=_np.float32)
        input_ids = tokenizer(goal, return_tensors="pt").input_ids
        goal_t = text_model.encoder(input_ids).last_hidden_state.detach().cpu().numpy()
        goal_[:len(goal_t[0]), :] = goal_t[0][:self._cfg.max_block_size]
        return goal_

    def decode_action(self, action_tensor):
        """Convert flat model predictions to flat actions in original units.

        Accepts [K*D] continuous predictions or [K*D*num_bins] discrete
        logits, optionally with leading batch dimensions. Returns [..., K*D]
        so evaluation can slice out each timestep's D action components.
        """
        import torch as _torch
        discrete = self._cfg.policy.discrete_actions
        if discrete.enabled:
            edges = _torch.linspace(
                discrete.lower, discrete.upper, discrete.num_bins + 1,
                dtype=action_tensor.dtype, device=action_tensor.device,
            )
            centers = (edges[:-1] + edges[1:]) / 2
            bin_logits = action_tensor.reshape(
                *action_tensor.shape[:-1],
                self._cfg.policy.action_stacking * self._cfg.action_dim,
                discrete.num_bins,
            )
            action_tensor = centers[bin_logits.argmax(dim=-1)]

        action_mean = _torch.tensor(np.repeat([self._cfg.dataset.action_mean], self._cfg.policy.action_stacking, axis=0).flatten(), 
                                   dtype=action_tensor.dtype, device=action_tensor.device)
        action_std = _torch.tensor(np.repeat([self._cfg.dataset.action_std], self._cfg.policy.action_stacking, axis=0).flatten(), 
                                  dtype=action_tensor.dtype, device=action_tensor.device)
        return (action_tensor * (action_std)) + action_mean

    def encode_action(self, action_float):
        """Encode actions to normalized space [-1, 1]"""
        import torch as _torch
        ## If the action_float has length greater than action_dim then use stacking otherwise just use normal standardiaztion vectors
        if action_float.shape[1] == len(self._cfg.dataset.action_mean):
            action_mean = _torch.tensor(self._cfg.dataset.action_mean, dtype=action_float.dtype, device=action_float.device)
            action_std = _torch.tensor(self._cfg.dataset.action_std, dtype=action_float.dtype, device=action_float.device)
            return (action_float - action_mean) / (action_std)  

        action_mean = _torch.tensor(np.repeat([self._cfg.dataset.action_mean], self._cfg.policy.action_stacking, axis=0).flatten(), 
                                   dtype=action_float.dtype, device=action_float.device)
        action_std = _torch.tensor(np.repeat([self._cfg.dataset.action_std], self._cfg.policy.action_stacking, axis=0).flatten(), 
                                  dtype=action_float.dtype, device=action_float.device)
        return (action_float - action_mean) / (action_std)

    def encode_pose(self, pose_tensor):
        """Encode pose to normalized space [-1, 1]"""
        import torch as _torch
        pose_mean = _torch.tensor(self._cfg.dataset.pose_mean, dtype=pose_tensor.dtype, device=pose_tensor.device)
        pose_std = _torch.tensor(self._cfg.dataset.pose_std, dtype=pose_tensor.dtype, device=pose_tensor.device)
        return (pose_tensor - pose_mean) / (pose_std)
    
    
    def decode_state(self, state_tensor):
        """
        Docstring for decode_state
        
        :param self: Description
        :param state_tensor: Description
        self._decode_state = lambda sinN: (sinN * state_std) + state_mean  # Undo mapping to [-1, 1]
        """
        import torch as _torch
        state_mean = _torch.tensor(self._cfg.dataset.state_mean, dtype=state_tensor.dtype, device=state_tensor.device)
        state_std = _torch.tensor(self._cfg.dataset.state_std, dtype=state_tensor.dtype, device=state_tensor.device)
        return (state_tensor * (state_std)) + state_mean
    
    def encode_state(self, state_float):
        """
        Docstring for encode_state
        
        :param self: Description
        :param state_float: Description
        self._encode_state = lambda sf:   (sf - state_mean)/(state_std) # encoder: take a float, output an integer
        """
        import torch as _torch
        state_mean = _torch.tensor(self._cfg.dataset.state_mean, dtype=state_float.dtype, device=state_float.device)
        state_std = _torch.tensor(self._cfg.dataset.state_std, dtype=state_float.dtype, device=state_float.device)
        return (state_float - state_mean) / (state_std)


@torch.no_grad()
def estimate_loss(model, dataset):
    """Evaluate fixed, noise-free samples without changing training mode/RNGs."""
    out = {}
    was_training = model.training
    model.eval()
    try:
        for split in ['train', 'val']:
            loss_sum = action_sse = first_action_sse = 0.0
            count = first_count = 0
            for k in range(model._cfg.eval_iters):
                X, x_pose, x_goal, x_goal_img, Y, last_action, y_mask, raw_actions = dataset.get_evaluation_batch(split, k)
                logits, loss = model(X, x_goal, x_goal_img, Y, pose=x_pose, last_action=last_action, target_mask=y_mask)
                decoded = model.decode_action(logits).reshape_as(raw_actions)
                valid = y_mask.unsqueeze(-1).expand_as(raw_actions)
                squared_error = (decoded - raw_actions).square().masked_fill(~valid, 0)
                n_valid = int(valid.sum().item())
                loss_sum += loss.item() * n_valid
                count += n_valid
                action_sse += squared_error.sum().item()
                first_action_sse += squared_error[:, 0].sum().item()
                first_count += int(valid[:, 0].sum().item())
            if count == 0 or first_count == 0:
                raise ValueError(f"No valid action targets in the {split} evaluation batches.")
            out[split] = loss_sum / count
            out[f"{split}/action_mse"] = action_sse / count
            out[f"{split}/first_action_mse"] = first_action_sse / first_count
    finally:
        model.train(was_training)
    return out

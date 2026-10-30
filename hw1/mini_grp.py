
  
import dill
import hydra
from omegaconf import DictConfig, OmegaConf
import threading
from queue import Queue
from pathlib import Path
import torch
import json
import time
from utils.training_artifacts import append_metrics, save_checkpoint

def get_inverse_sqrt_lambda(optimizer, warmup_steps):
    """
    Creates a lambda function for an inverse square root learning rate schedule 
    with a linear warmup phase.
    """
    def lr_lambda(current_step):
        # Ensure the step is at least 1 to avoid division by zero or log issues
        current_step += 1 
        # Linear warmup phase
        if current_step < warmup_steps:
            return float(current_step) / float(warmup_steps)
        # Inverse square root decay phase
        else:
            return float(warmup_steps) / float(current_step)**0.5
    return lr_lambda

@hydra.main(version_base=None, config_path="./conf", config_name="64pix-pose")
def my_main(cfg: DictConfig):
    torch.manual_seed(cfg.r_seed)
    log_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    print ("cfg:", OmegaConf.to_yaml(cfg))
    # device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # print("Using device: ", device, f"({torch.cuda.get_device_name(device)})" if torch.cuda.is_available() else "")
    # cfg.device = device

    wandb = None
    if not cfg.testing:
        import wandb
        # start a new wandb run to track this script
        wandb.init(
            project=cfg.experiment.project,
            # track hyperparameters and run metadata
            config= OmegaConf.to_container(cfg),
            name=cfg.experiment.name,
        )
        wandb.run.log_code(".")

    tokenizer = None
    text_model = None
    if cfg.dataset.encode_with_t5: ## Load T5 model
        # TODO:    
        ## Load the T5 model and tokenizer
        from transformers import T5Tokenizer, T5ForConditionalGeneration
        tokenizer = T5Tokenizer.from_pretrained('t5-small')
        text_model = T5ForConditionalGeneration.from_pretrained('t5-small').to(cfg.device)

    from mini_shuffel_buffer import CircularBuffer, get_dataset_portion

    # Load model based on configuration
    if cfg.model.type == "convnet":
        from grp_convnet import GRPConvNet
        from grp_convnet import estimate_loss
        model = GRPConvNet(cfg)
        print(f"Using ConvNet model")
    if cfg.model.type == "dense":
        from grp_convnet import PoseOnlyNet
        from grp_convnet import estimate_loss
        model = PoseOnlyNet(cfg)
        print(f"Using Dense model")
    else:
        from grp_model import GRP
        from grp_model import estimate_loss
        model = GRP(cfg)
        print(f"Using Transformer model")
    
    from sim_eval import eval_model_in_sim
    model.to(cfg.device)
    cBuffer = CircularBuffer(cfg.dataset.buffer_size, cfg, model)
    evaluation_manifest = cBuffer.prepare_evaluation()
    with (Path(log_dir) / "evaluation_samples.json").open("w") as output:
        json.dump(evaluation_manifest, output, indent=2)
    OmegaConf.save(cfg, Path(log_dir) / "effective_config.yaml", resolve=True)
    if wandb is not None:
        wandb.config.update(OmegaConf.to_container(cfg, resolve=True), allow_val_change=True)

    def allocated_memory_mb():
        return torch.cuda.memory_allocated(cfg.device) / 1e6 if torch.device(cfg.device).type == "cuda" else 0.0
    print(sum(p.numel() for p in model.parameters())/1e6, 'M parameters')
    ## Print the amount of memory used by the model
    print("Memory used by the model:", allocated_memory_mb(), "MB")
    ## Print the amount of memory used by the dataset cBuffer
    from pympler import asizeof
    cBuffer.print_mem_footprint()

    # create a PyTorch optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=0.1)
    # Select learning rate schedule based on configuration
    schedule_type = getattr(cfg, 'lr_schedule', 'inverse_sqrt')  # default to inverse_sqrt
    if schedule_type == 'linear':
        import torch.optim.lr_scheduler as lr_scheduler
        from torch.optim.lr_scheduler import LinearLR
        update_count = max(1, (cfg.max_iters + cfg.gradient_accumulation_steps - 1) // cfg.gradient_accumulation_steps)
        scheduler = LinearLR(optimizer, start_factor=1.0, end_factor=0.1, total_iters=update_count)
    else:  # inverse_sqrt
        lr_lambda = get_inverse_sqrt_lambda(optimizer, warmup_steps=1000)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    if "simple_env" in cfg.simEval:
        import simpler_env
        task_name = "widowx_carrot_on_plate"  # @param ["google_robot_pick_coke_can", "google_robot_move_near", "google_robot_open_drawer", "google_robot_close_drawer", "widowx_spoon_on_towel", "widowx_carrot_on_plate", "widowx_stack_cube", "widowx_put_eggplant_in_basket"]
        if 'env' in locals():
            print("Closing existing env")
            env.close()
            del env
        env = simpler_env.make(task_name)
        env_unwrapped = env.env.env.env ## Updated gymnasium wrapper adds lots of wrappers.

    shared_queue = Queue(maxsize=1)
    data_thread = threading.Thread(target=cBuffer.shuffle, args=(shared_queue,), daemon=True)
    data_thread.start()

    # Initialize cProfile if enabled
    profiler = None
    if cfg.profiler.enable:
        import cProfile, pstats
        profiler = cProfile.Profile()
        profiler.enable()

    training_started = time.perf_counter()
    optimizer_steps = 0
    checkpoint_interval = int(getattr(cfg, "checkpoint_interval", cfg.data_shuffel_interval))
    if checkpoint_interval < 1 or cfg.gradient_accumulation_steps < 1:
        raise ValueError("checkpoint_interval and gradient_accumulation_steps must be positive.")
    for iter in range(cfg.max_iters+1):
        if iter % cfg.eval_interval == 0 or iter == cfg.max_iters:
            losses = estimate_loss(model, cBuffer)
            metrics = {
                "iteration": iter, "optimizer_step": optimizer_steps,
                "elapsed_seconds": time.perf_counter() - training_started,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "train loss": losses["train"], "val loss": losses["val"],
                **{key: value for key, value in losses.items() if key not in ("train", "val")},
                "memory": allocated_memory_mb(),
                "buffer_size": asizeof.asizeof(cBuffer) / 1e6,
            }
            append_metrics(log_dir, metrics)
            print(f"step {iter}: train loss {losses['train']:.6f}, val loss {losses['val']:.6f}, "
                  f"val action MSE {losses['val/action_mse']:.6f}, "
                  f"val first-action MSE {losses['val/first_action_mse']:.6f}, "
                  f"memory {allocated_memory_mb():.2f} MB")
            if not cfg.testing:
                wandb.log(metrics, step=iter)
            if cfg.profiler.enable:
                stats = pstats.Stats(profiler)
                stats.sort_stats(pstats.SortKey.TIME).print_stats(20)

        if iter % checkpoint_interval == 0 or iter == cfg.max_iters:
            path_ = save_checkpoint(model, log_dir, iter)
            print(f"Model saved to {path_}")
        
        if cfg.simEval and (iter % cfg.eval_vid_iters == 0) and (iter !=0): ## Do this eval infrequently because it takes a fiar bit of compute
            if "simple_env" in cfg.simEval:
                # Note: moved import of `eval_model_in_sim` into `my_main` to avoid circular imports
                eval_model_in_sim(cfg, model, cfg.device, log_dir, env, env_unwrapped, 
                            wandb=wandb, iter_=iter, tokenizer=tokenizer, text_model=text_model)
            if "libero" in cfg.simEval:
                from sim_eval import eval_libero
                eval_libero(model, device=cfg.device, cfg=cfg, iter_=iter, log_dir=log_dir, 
                            tokenizer=tokenizer, text_model=text_model, wandb=wandb)

        if iter == cfg.max_iters:
            break

        if iter % cfg.data_shuffel_interval == 0 and iter > 0:
            ## Update the dataset
            shared_queue.put('shuffle')

        xb, xp, xg, xgi, yb, last_action, y_mask = cBuffer.get_batch_grp('train', cfg, cfg.batch_size)

        # evaluate the loss
        logits, loss = model(xb, xg, xgi, yb, pose=xp, last_action=last_action, target_mask=y_mask)
        
        # backward pass
        window_start = (iter // cfg.gradient_accumulation_steps) * cfg.gradient_accumulation_steps
        window_size = min(cfg.gradient_accumulation_steps, cfg.max_iters - window_start)
        (loss / window_size).backward()

        if (iter + 1) % cfg.gradient_accumulation_steps == 0 or iter + 1 == cfg.max_iters:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer_steps += 1
            optimizer.zero_grad(set_to_none=True)

    if not cfg.testing:
        wandb.finish()
    shared_queue.put(None)
    data_thread.join()
    
    # Disable and print profiling results if enabled
    if profiler is not None:
        profiler.disable()
        import pstats
        stats = pstats.Stats(profiler)
        stats.sort_stats('cumulative')
        print("\n=== cProfile Results ===")
        stats.print_stats(30)  # Print top 30 functions
        stats.dump_stats("profile.prof")
        print("Profile saved to profile.prof")
    
    return losses['val']
 
if __name__ == "__main__":
    results = my_main()
    print("results:", results)

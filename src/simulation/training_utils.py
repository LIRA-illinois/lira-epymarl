def train_replay_updates(
    buffer,
    learner,
    args,
    *,
    n_updates,
    t_env,
    episode_num,
):
    train_many = getattr(learner, "train_many", None)
    block_size = getattr(learner, "update_block_size", 1)
    if not callable(train_many):
        block_size = 1
    block_size = int(block_size)
    if block_size < 1:
        raise ValueError("Learner update_block_size must be positive.")

    update_idx = 0
    while update_idx < n_updates:
        block = []
        block_end = min(update_idx + block_size, n_updates)
        for _ in range(update_idx, block_end):
            if not buffer.can_sample(args.batch_size):
                break

            episode_sample = buffer.sample(args.batch_size)
            max_t = episode_sample.max_t_filled()
            episode_sample = episode_sample[:, :max_t]
            if episode_sample.device != args.device:
                episode_sample.to(args.device)
            block.append(episode_sample)

        if not block:
            break
        if len(block) > 1:
            train_many(block, t_env)
        else:
            learner.train(
                block[0],
                t_env,
                episode_num + update_idx,
            )
        update_idx += len(block)

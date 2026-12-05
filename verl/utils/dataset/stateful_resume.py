"""Restore the sampling sequence across both mid-epoch and boundary checkpoints."""


def restore_dataloader_state(dataloader, state, *, at_epoch_boundary: bool) -> str:
    """Keep sampler RNG even when the checkpoint's iterator is exhausted.

    A checkpoint written after the last batch can precede the iterator's final
    StopIteration. Finish that restored iterator before starting the next epoch.
    The trainer's step count can differ from consumed batches (e.g. filtering),
    so rewind if the saved iterator actually still contains a batch.
    """
    dataloader.load_state_dict(state)
    if at_epoch_boundary:
        iterator = iter(dataloader)
        try:
            next(iterator)
        except StopIteration:
            return "epoch_boundary"
        else:
            # Do not discard a batch when the trainer's epoch estimate differs
            # from the dataloader's actual saved position.
            dataloader.load_state_dict(state)
    return "within_epoch"

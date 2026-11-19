"""Named instance storage for reusable configurations."""


class Registry[T]:
    """Store named instances without silently replacing existing entries."""

    def __init__(self) -> None:
        """Initialize an empty registry."""
        self._items: dict[str, T] = {}

    def register(self, key: str, value: T) -> None:
        """Register an already constructed value.

        Args:
            key: Unique preset name.
            value: Instance to associate with the name.

        Raises:
            KeyError: If the name is already registered.
        """
        if key in self._items:
            raise KeyError(f"'{key}' is already registered.")
        self._items[key] = value

    def get(self, key: str) -> T:
        """Return a registered instance, raising KeyError for missing names."""
        return self._items[key]

    def __getitem__(self, key: str) -> T:
        """Return the instance registered under key."""
        return self.get(key)

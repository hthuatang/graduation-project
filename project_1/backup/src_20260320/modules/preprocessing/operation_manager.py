class OperationManager:
    def __init__(self, max_history=10):
        self.undo_stack = []
        self.redo_stack = []
        self.max_history = max_history
    
    def save_state(self, state_data):
        self.undo_stack.append(state_data.copy())
        if len(self.undo_stack) > self.max_history:
            self.undo_stack.pop(0)
        self.redo_stack.clear()
    
    def undo(self):
        if not self.undo_stack:
            return None
        
        state = self.undo_stack.pop()
        self.redo_stack.append(state)
        return state
    
    def redo(self):
        if not self.redo_stack:
            return None
        
        state = self.redo_stack.pop()
        self.undo_stack.append(state)
        return state
    
    def can_undo(self):
        return len(self.undo_stack) > 0
    
    def can_redo(self):
        return len(self.redo_stack) > 0
    
    def clear(self):
        self.undo_stack.clear()
        self.redo_stack.clear()
    
    def get_undo_count(self):
        return len(self.undo_stack)
    
    def get_redo_count(self):
        return len(self.redo_stack)

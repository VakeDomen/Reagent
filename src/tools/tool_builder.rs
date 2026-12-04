use std::{collections::HashMap, future::Future, pin::Pin, sync::Arc};

use serde_json::Value;

use crate::{PostFnHook, PreFnHook, ToolExecutionError};

use super::tool::{AsyncToolFn, Function, FunctionParameters, Property, Tool, ToolType};

/// Errors that can occur while building a [`Tool`] with [`ToolBuilder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolBuilderError {
    /// Missing function name (`function_name` is required).
    MissingFunctionName,
    /// Missing function description (`function_description` is required).
    MissingFunctionDescription,
    /// Missing executor function (`executor` is required).
    MissingExecutor,
}

impl std::fmt::Display for ToolBuilderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ToolBuilderError::MissingFunctionName => write!(f, "Function name is required."),
            ToolBuilderError::MissingFunctionDescription => {
                write!(f, "Function description is required.")
            }
            ToolBuilderError::MissingExecutor => {
                write!(f, "Executor function is required for the tool.")
            }
        }
    }
}

impl std::error::Error for ToolBuilderError {}

pub type ExecutorFn = Arc<
    dyn Fn(Value) -> Pin<Box<dyn Future<Output = Result<String, ToolExecutionError>> + Send>>
        + Send
        + Sync,
>;
/// Builder pattern for constructing a [`Tool`].
///
/// Example:
/// ```rust
/// use reagent_rs::tools::{ToolBuilder, Tool};
/// use std::sync::Arc;
/// use serde_json::Value;
///
/// let tool = ToolBuilder::new()
///     .function_name("echo")
///     .function_description("Echoes back the input string")
///     .add_required_property("text", "string", "The text to echo")
///     .executor(Arc::new(|args: Value| {
///         Box::pin(async move {
///             Ok(format!("Echo: {}", args["text"]))
///         })
///     }))
///     .build()
///     .unwrap();
///
/// assert_eq!(tool.function.name, "echo");
/// ```
#[derive(Default)]
pub struct ToolBuilder {
    tool_type: Option<ToolType>,
    function_name: Option<String>,
    function_description: Option<String>,
    function_properties: HashMap<String, Property>,
    function_required: Vec<String>,
    executor: Option<AsyncToolFn>,

    preExecutionHook: Option<PreFnHook>,
    postExecutionHook: Option<PostFnHook>,
}

impl std::fmt::Debug for ToolBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolBuilder")
            .field("tool_type", &self.tool_type)
            .field("function_name", &self.function_name)
            .field("function_description", &self.function_description)
            .field("function_properties", &self.function_properties)
            .field("function_required", &self.function_required)
            .field("executor", &self.executor.as_ref().map(|_| "<async_fn>")) // Show placeholder if executor is Some
            .finish()
    }
}

impl ToolBuilder {
    /// Creates a new `ToolBuilder`.
    /// By default, `tool_type` will be `ToolType::Function`
    pub fn new() -> Self {
        ToolBuilder {
            tool_type: Some(ToolType::Function),
            function_properties: HashMap::new(),
            function_required: Vec::new(),
            ..Default::default()
        }
    }

    /// Sets the type of the tool.
    /// Defaults to `ToolType::Function`.
    pub fn tool_type(mut self, tool_type: ToolType) -> Self {
        self.tool_type = Some(tool_type);
        self
    }

    /// Sets the name of the function for the tool. (Required)
    pub fn function_name(mut self, name: impl Into<String>) -> Self {
        self.function_name = Some(name.into());
        self
    }

    /// Sets the description of the function for the tool. (Required)
    pub fn function_description<T>(mut self, description: T) -> Self
    where
        T: Into<String>,
    {
        self.function_description = Some(description.into());
        self
    }

    /// Adds a property to the function's parameters.
    ///
    /// # parameters
    /// - `name` - The name of the property.
    /// - `property_type` - The JSON schema type of the property (e.g., "string", "number", "boolean").
    /// - `description` - A description of what the property represents.
    pub fn add_property(
        mut self,
        name: impl Into<String>,
        property_type: impl Into<String>,
        description: impl Into<String>,
    ) -> Self {
        self.function_properties.insert(
            name.into(),
            Property {
                property_type: property_type.into(),
                description: description.into(),
            },
        );
        self
    }

    /// Marks a property as required for the function.
    /// The property must have been previously added using `add_property`.
    pub fn add_required_property(
        mut self,
        name: impl Into<String>,
        property_type: impl Into<String>,
        description: impl Into<String>,
    ) -> Self {
        let name = name.into();
        self.function_properties.insert(
            name.clone(),
            Property {
                property_type: property_type.into(),
                description: description.into(),
            },
        );
        self.function_required.push(name);
        self
    }

    /// Sets the asynchronous executor function for the tool. (Required for building)
    pub fn executor(mut self, exec: AsyncToolFn) -> Self {
        self.executor = Some(exec);
        self
    }

    /// Sets an asynchronous pre-execution hook.
    ///
    /// The hook receives the tool arguments and returns `(should_execute, args)`,
    /// where `args` may be modified. Returning `false` aborts execution. Pass the
    /// `async fn` directly:
    ///
    /// ```ignore
    /// async fn pre(args: Value) -> (bool, Value) {
    ///     (true, args)
    /// }
    ///
    /// .pre_execution_hook_fn(pre)
    /// ```
    pub fn pre_execution_hook_fn<F, Fut>(mut self, f: F) -> Self
    where
        F: Fn(Value) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = (bool, Value)> + Send + 'static,
    {
        let exec: PreFnHook = Arc::new(move |args: Value| Box::pin(f(args)));
        self.preExecutionHook = Some(exec);
        self
    }

    /// Sets an asynchronous post-execution hook.
    ///
    /// The hook receives the result of the execution for inspection. Pass the
    /// `async fn` directly:
    ///
    /// ```ignore
    /// async fn post(result: Result<Value, ToolExecutionError>) {
    ///     println!("{result:?}");
    /// }
    ///
    /// .post_execution_hook_fn(post)
    /// ```
    pub fn post_execution_hook_fn<F, Fut>(mut self, f: F) -> Self
    where
        F: Fn(Result<Value, ToolExecutionError>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        let exec: PostFnHook = Arc::new(move |result| Box::pin(f(result)));
        self.postExecutionHook = Some(exec);
        self
    }

    pub fn executor_fn<F, Fut>(mut self, f: F) -> Self
    where
        F: Fn(Value) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Value, crate::ToolExecutionError>> + Send + 'static,
    {
        let exec: AsyncToolFn = Arc::new(move |v: Value| Box::pin(f(v)));
        self.executor = Some(exec);
        self
    }
    /// Consumes the builder and attempts to create a `Tool`.
    ///
    /// # Errors
    /// Returns a `ToolBuilderError` if required fields are missing.
    pub fn build(self) -> Result<Tool, ToolBuilderError> {
        let function_name = self
            .function_name
            .ok_or(ToolBuilderError::MissingFunctionName)?;
        let function_description = self
            .function_description
            .ok_or(ToolBuilderError::MissingFunctionDescription)?;
        let executor = self.executor.ok_or(ToolBuilderError::MissingExecutor)?; // Check for executor

        let parameters = FunctionParameters {
            param_type: "object".to_string(),
            properties: self.function_properties,
            required: self.function_required,
        };

        let function = Function {
            name: function_name,
            description: function_description,
            parameters,
        };

        Ok(Tool {
            tool_type: self.tool_type.unwrap_or(ToolType::Function),
            function,
            executor,
            preExecutionHook: self.preExecutionHook,
            postExecutionHook: self.postExecutionHook,
        })
    }
}

// In your tool_builder.rs or a dedicated test module
#[cfg(test)]
mod tests {
    use super::*; // Imports ToolBuilder, ToolBuilderError
    use crate::AsyncToolFn;
    use serde_json::Value;
    use std::sync::Arc;

    // A simple placeholder executor for testing definitions
    fn create_dummy_executor() -> AsyncToolFn {
        Arc::new(|_args: Value| {
            Box::pin(async { Ok(Value::String("dummy execution".to_string())) })
        })
    }

    #[test]
    fn tool_builder_valid_tool() {
        let tool_result = ToolBuilder::new()
            .function_name("test_tool")
            .function_description("A tool for testing")
            .add_required_property("param1", "string", "A string parameter")
            .executor(create_dummy_executor())
            .build();

        assert!(tool_result.is_ok());
        let tool = tool_result.unwrap();
        assert_eq!(tool.function.name, "test_tool");
        assert_eq!(
            tool.function
                .parameters
                .properties
                .get("param1")
                .unwrap()
                .property_type,
            "string"
        );
        assert!(tool
            .function
            .parameters
            .required
            .contains(&"param1".to_string()));
    }

    #[test]
    fn tool_builder_missing_name_fails() {
        let tool_result = ToolBuilder::new()
            .function_description("A tool missing a name")
            .executor(create_dummy_executor())
            .build();
        assert!(tool_result.is_err());
        assert_eq!(
            tool_result.unwrap_err(),
            ToolBuilderError::MissingFunctionName
        );
    }

    #[test]
    fn tool_builder_missing_description_fails() {
        let tool_result = ToolBuilder::new()
            .function_name("test_tool_no_desc")
            .executor(create_dummy_executor())
            .build();
        assert!(tool_result.is_err());
        // Assuming you have a MissingFunctionDescription error variant
        assert_eq!(
            tool_result.unwrap_err(),
            ToolBuilderError::MissingFunctionDescription
        );
    }

    #[test]
    fn tool_builder_missing_executor_fails() {
        let tool_result = ToolBuilder::new()
            .function_name("test_tool_no_exec")
            .function_description("A tool missing an executor")
            .build();
        assert!(tool_result.is_err());
        // Assuming you have a MissingExecutor error variant
        assert_eq!(tool_result.unwrap_err(), ToolBuilderError::MissingExecutor);
    }

    #[test]
    fn pre_and_post_hooks_run_in_order() {
        use serde_json::json;
        use std::sync::Mutex;

        static CALLS: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

        async fn pre(mut args: Value) -> (bool, Value) {
            CALLS.lock().unwrap().push("pre");
            (true, args)
        }

        async fn post(_result: Result<Value, ToolExecutionError>) {
            CALLS.lock().unwrap().push("post");
        }

        let tool = ToolBuilder::new()
            .function_name("hooked_tool")
            .function_description("A tool with hooks")
            .executor_fn(|_args| async { Ok(Value::Null) })
            .pre_execution_hook_fn(pre)
            .post_execution_hook_fn(post)
            .build()
            .unwrap();

        let result = futures::executor::block_on(tool.execute(json!({})));

        assert!(result.is_ok());
        assert_eq!(*CALLS.lock().unwrap(), vec!["pre", "post"]);
    }

    #[test]
    fn pre_hook_can_abort_execution() {
        use serde_json::json;
        use std::sync::atomic::{AtomicUsize, Ordering};

        static EXECUTOR_CALLS: AtomicUsize = AtomicUsize::new(0);
        static POST_CALLS: AtomicUsize = AtomicUsize::new(0);

        async fn deny(args: Value) -> (bool, Value) {
            (false, args)
        }

        async fn post(_result: Result<Value, ToolExecutionError>) {
            POST_CALLS.fetch_add(1, Ordering::SeqCst);
        }

        let tool = ToolBuilder::new()
            .function_name("aborted_tool")
            .function_description("A tool whose pre-hook aborts execution")
            .executor_fn(|_args| async {
                EXECUTOR_CALLS.fetch_add(1, Ordering::SeqCst);
                Ok(Value::Null)
            })
            .pre_execution_hook_fn(deny)
            .post_execution_hook_fn(post)
            .build()
            .unwrap();

        let result = futures::executor::block_on(tool.execute(json!({})));

        assert!(matches!(
            result,
            Err(crate::ToolExecutionError::ExecutionFailed(_))
        ));
        assert_eq!(EXECUTOR_CALLS.load(Ordering::SeqCst), 0);
        assert_eq!(POST_CALLS.load(Ordering::SeqCst), 0);
    }
}

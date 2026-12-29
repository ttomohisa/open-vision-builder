// Static comparison of the embedded FP32 backbone format from prepare_model.py.
// Never instantiate a session or follow external tensor references.
import { fromBinary } from '@bufbuild/protobuf';
import { ModelProtoSchema, type TensorProto } from 'onnx-buf';
import { isDeepStrictEqual } from 'node:util';

// Compare decoded FP32 values even if one protobuf uses float_data instead of raw_data.
function fp32(tensor: TensorProto) {
  const raw = tensor.rawData;
  const count = raw?.length ? raw.length / 4 : tensor.floatData.length;
  if (tensor.dataType !== 1 || tensor.externalData.length || tensor.dataLocation === 1 || tensor.segment ||
      (raw?.length && tensor.floatData.length) || !Number.isSafeInteger(count) || count === 0 ||
      tensor.dims.some(d => d <= 0n) || tensor.dims.reduce((n, d) => n * d, 1n) !== BigInt(count)) {
    throw new Error('Expected embedded FP32 initializers');
  }
  const view = raw?.length ? new DataView(raw.buffer, raw.byteOffset, raw.byteLength) : null;
  const values = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const value = view ? view.getFloat32(4 * i, true) : tensor.floatData[i];
    if (!Number.isFinite(value)) throw new Error('Non-finite initializer');
    values[i] = value;
  }
  return values;
}

function parts(bytes: Uint8Array) {
  const { graph, irVersion, opsetImport, functions, trainingInfo, configuration, ...modelMetadata } =
    fromBinary(ModelProtoSchema, bytes);
  if (!graph?.node.length || !graph.initializer.length || functions.length || trainingInfo.length ||
      configuration.length || graph.sparseInitializer.length ||
      graph.node.some(n => n.attribute.some(a => a.g || a.graphs.length || a.t || a.tensors.length ||
        a.sparseTensor || a.sparseTensors.length))) {
    throw new Error('Unsupported backbone graph');
  }

  const { initializer, node, name, docString, metadataProps, ...io } = graph;
  const layout = new Map();
  const values = new Map<string, Float32Array>();
  const tensorMetadata = new Map();
  for (const tensor of initializer) {
    const { name, dataType, dims } = tensor;
    if (!name || values.has(name)) throw new Error('Expected unique initializer names');
    layout.set(name, { dataType, dims });
    values.set(name, fp32(tensor));
    tensorMetadata.set(name, { docString: tensor.docString, metadataProps: tensor.metadataProps });
  }
  const nodes = node.map(({ docString, metadataProps, ...operation }) => operation);
  const nodeMetadata = node.map(({ docString, metadataProps }) => ({ docString, metadataProps }));
  return {
    graph: { irVersion, opsetImport, ...io, nodes, layout },
    values,
    metadata: { modelMetadata, name, docString, metadataProps, nodeMetadata, tensorMetadata },
  };
}

export function compareClassifierOnnx(measured: Uint8Array, current: Uint8Array) {
  const left = parts(measured), right = parts(current);
  const sameLayout = isDeepStrictEqual(left.graph.layout, right.graph.layout);
  const changed = sameLayout ? [...left.values].filter(([name, data]) =>
    !isDeepStrictEqual(data, right.values.get(name))).length : null;
  return {
    graphMatches: isDeepStrictEqual(left.graph, right.graph),
    initializerLayoutMatches: sameLayout,
    initializerValuesMatch: changed === null ? null : changed === 0,
    changedInitializers: changed,
    metadataMatches: isDeepStrictEqual(left.metadata, right.metadata),
  };
}
